"""Step 2 - event-driven mission simulator and re-tasking policies (v0.2).

New in v0.2:
  - energy: a vehicle with a limited endurance spends it while driving and working, and the planners
    only give it work it can finish and still drive home from
  - intermittent communication: a communication-limited vehicle (the underwater one) can only receive
    new orders at fixed 'surfacing' times; until then it carries on with the orders it already has,
    even if they were cancelled in the meantime (that work is counted as wasted)
  - blocked zones: at some moment part of the map becomes impassable and travel costs change

Run it on its own for a quick check:   python mission_sim.py
"""
import heapq
import time

from mission_core import (INF, get_world, initial_plan, insert_tasks, make_scenario, solve_vrp)

INIT_MS = 400     # solver time for the shared first plan (same for every policy)

POLICIES = ['none', 'repair', 'auction', 'resolve']
POLICY_INFO = {
    'none': 'no re-tasking (fixed plan; failed vehicle\'s tasks and new tasks are lost)',
    'repair': 'local repair: cheapest insertion of affected tasks, global objective',
    'auction': 'decentralized auction: vehicles bid, lowest bid wins',
    'resolve': 'full re-solve of all pending tasks with OR-Tools after every event',
}


class Sim:
    """Discrete-event simulation of a fleet executing a mission under events.

    A vehicle that has started a task is committed to it (it cannot be reassigned until it
    finishes or the vehicle fails). Planning always starts from where each vehicle will be
    when it finishes its current work.
    """

    def __init__(self, scn, policy, ms=250):
        self.scn, self.policy, self.ms = scn, policy, ms
        self.view = dict(scn)        # what the planners see: its travel costs change when a zone is blocked
        self.t = 0.0
        self.veh = {v['id']: dict(id=v['id'], speed=v['speed'], alive=True, node=0, current=None,
                                  busy_until=0.0, queue=[], pending=[], token=0, dist=0.0, leg=None,
                                  endurance=v.get('endurance', INF), used=0.0,
                                  comm_limited=bool(v.get('comm_limited', False)))
                    for v in scn['fleet']}
        self.windows = sorted(e['t'] for e in scn['events'] if e['kind'] == 'comm_window')
        self.contact_now = False
        self.status, self.owner = {}, {}
        self.start_t, self.done_t = {}, {}
        self.pool = []
        self.cancelled = set()
        self.wasted = 0
        self.owner_changes = 0
        self.heap, self.seq = [], 0
        self.segments = []           # (vehicle, task, depart, arrive, finish, from_node) for the plots
        self.failed_at = {}
        self.log = []
        self.replans, self.replan_ms = 0, 0.0
        for k, task in scn['tasks'].items():
            if task['release'] == 0.0:
                self.status[k] = 'pending'
                self.pool.append(k)
        for e in scn['events']:
            self._push(e['t'], 'event', e)

    # ------------------------------------------------------------ plumbing
    def _push(self, t, kind, payload):
        self.seq += 1
        heapq.heappush(self.heap, (t, 0 if kind == 'finish' else 1, self.seq, kind, payload))

    def _log(self, text):
        self.log.append((self.t, text))

    def _next_window(self):
        if self.contact_now:
            return self.t
        for w in self.windows:
            if w > self.t + 1e-9:
                return w
        return INF

    def planning_vehicles(self):
        """Alive vehicles as the planner sees them: where and when each becomes free, and its energy."""
        D, svc = self.view['D'], self.scn['service']
        out = []
        for v in self.veh.values():
            if not v['alive']:
                continue
            if v['current'] is not None:
                node, avail = v['current'], v['busy_until']
            else:
                node, avail = v['node'], self.t
            energy = v['endurance'] - v['used']          # what is left once the current task is done
            queue = list(v['queue'])
            if v['comm_limited']:
                # the vehicle will carry out the orders it already has; new orders reach it at the next surfacing
                pos, t = node, avail
                for k in queue:
                    cost = D[pos, k] / v['speed'] + svc[k]
                    t += cost
                    energy -= cost
                    pos = k
                avail = max(t, self._next_window())
                node, queue = pos, list(v['pending'])
                if avail == INF:
                    continue                             # it will never surface again
            out.append(dict(id=v['id'], speed=v['speed'], node=node, avail_t=avail, queue=queue,
                            energy=max(energy, 0.0)))
        return out

    def set_queues(self, queues):
        for vid, q in queues.items():
            v = self.veh[vid]
            old = set(v['pending'] if v['comm_limited'] else v['queue'])
            for k in q:
                if self.owner.get(k) not in (None, vid):
                    self.owner_changes += 1
                self.owner[k] = vid
                self.status[k] = 'queued'
            if v['comm_limited']:
                v['pending'] = list(q)
            else:
                v['queue'] = list(q)
            for k in old - set(q):                       # the planner dropped these (for example no energy)
                self.status[k] = 'pending'
                self.pool.append(k)
        assigned = {k for q in queues.values() for k in q}
        self.pool = [k for k in dict.fromkeys(self.pool) if k not in assigned]

    def _sync_comm(self):
        n = 0
        for v in self.veh.values():
            if v['alive'] and v['comm_limited'] and v['pending']:
                n += len(v['pending'])
                v['queue'].extend(v['pending'])
                v['pending'] = []
        return n

    def _start(self, v):
        k = v['queue'].pop(0)
        d = float(self.view['D'][v['node'], k])
        from_node = v['node']
        arrive = self.t + d / v['speed']
        finish = arrive + self.scn['service'][k]
        v['current'], v['busy_until'], v['leg'] = k, finish, (self.t, arrive, d)
        v['dist'] += d
        v['used'] += finish - self.t                     # energy = seconds of driving and working
        self.status[k] = 'active'
        self.start_t[k] = arrive
        self.segments.append((v['id'], k, self.t, arrive, finish, from_node))
        self._push(finish, 'finish', (v['id'], k, v['token']))

    def _kick(self):
        for v in self.veh.values():
            if v['alive'] and v['current'] is None and v['queue']:
                self._start(v)

    def _replan(self, reason):
        t0 = time.perf_counter()
        computed = POLICY_FUNCS[self.policy](self, reason)
        if computed and reason != 'start':        # the first plan is shared, so it is not counted
            self.replans += 1
            self.replan_ms += (time.perf_counter() - t0) * 1000.0

    # ------------------------------------------------------------ events
    def _handle(self, e):
        kind = e['kind']
        if kind == 'vehicle_failed':
            v = self.veh[e['vehicle']]
            if not v['alive']:
                return
            v['alive'] = False
            v['token'] += 1                                   # cancels its pending finish event
            self.failed_at[v['id']] = self.t
            lost = list(v['queue']) + list(v['pending'])
            if v['current'] is not None:
                lost.insert(0, v['current'])
                depart, arrive, d = v['leg']                  # only count the distance actually driven
                driven = d * min(max(self.t - depart, 0.0), arrive - depart) / max(arrive - depart, 1e-9)
                v['dist'] -= d - driven
            v['current'], v['queue'], v['pending'] = None, [], []
            for k in lost:
                self.status[k] = 'pending'
                self.pool.append(k)
            self._log(f'{v["id"]} FAILED, {len(lost)} task(s) need a new owner')
            self._replan('failure')
        elif kind == 'task_added':
            k = e['task']
            self.status[k] = 'pending'
            self.pool.append(k)
            self._log(f'urgent task {k} appears (deadline t={self.scn["tasks"][k]["deadline"]:.0f} s)')
            self._replan('added')
        elif kind == 'task_cancelled':
            k = e['task']
            if self.status.get(k) in ('pending', 'queued'):
                if k in self.pool:
                    self.pool.remove(k)
                carried_on = False
                for v in self.veh.values():
                    if k in v['pending']:
                        v['pending'].remove(k)
                    if k in v['queue']:
                        if v['comm_limited']:
                            carried_on = True                 # out of contact: it will still do this task
                        else:
                            v['queue'].remove(k)
                self.cancelled.add(k)
                if carried_on:
                    self._log(f'task {k} cancelled, but its vehicle is out of contact and will still do it')
                else:
                    self.status[k] = 'cancelled'
                    self._log(f'task {k} cancelled')
                self._replan('cancelled')
            else:
                self._log(f'task {k} cancel request ignored (already under way or done)')
        elif kind == 'zone_blocked':
            self.view = dict(self.view, D=self.scn['zones'][e['zone']]['D'])
            self._log('a zone of the map is blocked, travel costs change')
            self._replan('zone')
        elif kind == 'comm_window':
            n = self._sync_comm()
            if n:
                self._log(f'underwater vehicle surfaces: {n} new order(s) delivered')
        self._kick()

    def run(self):
        self.contact_now = True                   # everybody is in contact at the harbor at the start
        self._replan('start')
        self._sync_comm()
        self.contact_now = False
        self._kick()
        while self.heap:
            t, _, _, kind, payload = heapq.heappop(self.heap)
            self.t = t
            if kind == 'finish':
                vid, k, token = payload
                v = self.veh[vid]
                if token != v['token'] or not v['alive']:
                    continue
                v['node'], v['current'] = k, None
                self.status[k] = 'done'
                self.done_t[k] = t
                if k in self.cancelled:
                    self.wasted += 1              # a cancelled task that was carried out anyway
                self._kick()
            else:
                self._handle(payload)
        return self.metrics()

    # ------------------------------------------------------------ results
    def metrics(self):
        tasks = self.scn['tasks']
        valid = [k for k in self.status if k not in self.cancelled]
        done = [k for k in valid if self.status[k] == 'done']
        urgent = [k for k in valid if tasks[k]['urgent']]
        ontime = [k for k in urgent if self.status[k] == 'done' and self.start_t[k] <= tasks[k]['deadline']]
        resp = [self.start_t[k] - tasks[k]['release'] for k in urgent if self.status[k] == 'done']
        return dict(
            policy=self.policy, seed=self.scn['seed'],
            completed_pct=100.0 * len(done) / len(valid) if valid else 100.0,
            urgent_ontime_pct=100.0 * len(ontime) / len(urgent) if urgent else float('nan'),
            makespan_min=max([self.done_t[k] for k in done], default=0.0) / 60.0,
            distance_km=sum(v['dist'] for v in self.veh.values()) / 1000.0,
            response_s=sum(resp) / len(resp) if resp else float('nan'),
            replans=self.replans, replan_ms=self.replan_ms,
            reassigned=self.owner_changes, lost=len(valid) - len(done), wasted=self.wasted)


# ------------------------------------------------------------ policies
def _first_plan(sim):
    sim.set_queues(initial_plan(sim.scn, INIT_MS))       # same OR-Tools plan for none/repair/resolve


def policy_none(sim, reason):
    if reason == 'start':
        _first_plan(sim)
        return True
    return False                                         # no re-tasking at all


def policy_repair(sim, reason):
    if reason == 'start':
        _first_plan(sim)
        return True
    if reason in ('failure', 'added') and sim.pool:
        sim.set_queues(insert_tasks(sim.planning_vehicles(), sim.pool, sim.view, 'repair'))
        return True
    return False


def policy_auction(sim, reason):
    if reason == 'start' or (reason in ('failure', 'added') and sim.pool):
        sim.set_queues(insert_tasks(sim.planning_vehicles(), sim.pool, sim.view, 'auction'))
        return True
    return False


def policy_resolve(sim, reason):
    if reason == 'start':
        _first_plan(sim)
        return True
    vehicles = sim.planning_vehicles()
    pending = [k for v in vehicles for k in v['queue']] + sim.pool
    if not vehicles or not pending:
        return False
    sim.set_queues(solve_vrp(vehicles, pending, sim.view, sim.ms))
    return True


POLICY_FUNCS = {'none': policy_none, 'repair': policy_repair, 'auction': policy_auction,
                'resolve': policy_resolve}


def run_scenario(scn, policy, ms=250):
    sim = Sim(scn, policy, ms)
    return sim, sim.run()


# ------------------------------------------------------------ quick check
if __name__ == '__main__':
    get_world()
    scn = make_scenario(seed=1, n_failures=1)
    print('events:')
    for e in scn['events']:
        extra = e.get('vehicle', e.get('task'))
        print(f'  t={e["t"]:6.0f} s  {e["kind"]:15s} {extra if extra is not None else ""}')
    print()
    print(f'{"policy":8s} {"done%":>6s} {"urgent%":>8s} {"makespan":>9s} {"dist km":>8s} '
          f'{"resp s":>7s} {"replans":>7s} {"ms":>6s} {"moved":>6s}')
    for p in POLICIES:
        sim, m = run_scenario(scn, p)
        print(f'{p:8s} {m["completed_pct"]:6.1f} {m["urgent_ontime_pct"]:8.1f} {m["makespan_min"]:9.1f} '
              f'{m["distance_km"]:8.2f} {m["response_s"]:7.0f} {m["replans"]:7d} {m["replan_ms"]:6.0f} '
              f'{m["reassigned"]:6d}')
    print('\nevent log (resolve policy):')
    sim, _ = run_scenario(scn, 'resolve')
    for t, text in sim.log:
        print(f'  t={t:6.0f} s  {text}')
