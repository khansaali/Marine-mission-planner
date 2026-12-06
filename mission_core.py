"""Step 1 - world, travel costs, scenarios and allocators for the marine mission planner (v0.2).

New in v0.2: vehicle energy limits, intermittent communication for the underwater vehicle,
blocked zones that appear during the mission.

Run it on its own for a quick check:   python mission_core.py
"""
import math
import random
import time

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# ---------------------------------------------------------------- world (meters)
SIZE = 1000.0              # 1 km x 1 km operating area
CELL = 10.0                # grid resolution, m
N = int(SIZE / CELL)       # 100 x 100 cells
MARGIN = 20.0              # safety margin around obstacles, m
DEPOT = (60.0, 60.0)       # harbor

# ('circle', cx, cy, r) = island | ('rect', x0, y0, x1, y1) = shoal / restricted zone
OBSTACLES = [
    ('circle', 350, 400, 90),
    ('circle', 700, 650, 70),
    ('rect', 450, 150, 600, 300),
    ('rect', 150, 700, 300, 850),
]

FLEET = [
    {'id': 'ASV-1', 'speed': 3.0},   # surface vehicles, m/s
    {'id': 'ASV-2', 'speed': 3.0},
    {'id': 'AUV-1', 'speed': 1.5},   # slower underwater vehicle
]

INF = float('inf')
LATE_W = 5.0   # one second of lateness is as bad as five seconds of extra finishing time

_S2 = math.sqrt(2)
_MOVES = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
          (-1, -1, _S2), (-1, 1, _S2), (1, -1, _S2), (1, 1, _S2)]


class World:
    """Grid map of the operating area with obstacle-avoiding shortest paths."""

    def __init__(self, extra=()):
        self.extra = list(extra)                 # extra ('rect', x0, y0, x1, y1) obstacles, e.g. blocked zones
        self.occ = self._grid()
        self.graph = self._graph()
        d0 = dijkstra(self.graph, directed=True, indices=[self._index(*self.cell(*DEPOT))])
        self.dist0 = d0[0]                       # distance from the harbor to every cell

    def _grid(self):
        occ = np.zeros((N, N), bool)             # occ[row, col], row = y index
        ys, xs = np.mgrid[0:N, 0:N]
        cx, cy = (xs + 0.5) * CELL, (ys + 0.5) * CELL
        for o in OBSTACLES + self.extra:
            if o[0] == 'circle':
                _, ox, oy, r = o
                occ |= np.hypot(cx - ox, cy - oy) <= r + MARGIN
            else:
                _, x0, y0, x1, y1 = o
                occ |= ((cx >= x0 - MARGIN) & (cx <= x1 + MARGIN) &
                        (cy >= y0 - MARGIN) & (cy <= y1 + MARGIN))
        return occ

    def _graph(self):
        free = ~self.occ
        r, c = np.mgrid[0:N, 0:N]
        src, dst, wts = [], [], []
        for dr, dc, w in _MOVES:
            nr, nc = r + dr, c + dc
            ok = (nr >= 0) & (nr < N) & (nc >= 0) & (nc < N)
            nrc, ncc = np.clip(nr, 0, N - 1), np.clip(nc, 0, N - 1)
            ok &= free & free[nrc, ncc]
            if dr and dc:                        # no cutting corners through obstacles
                ok &= free[nrc, c] & free[r, ncc]
            src.append((r * N + c)[ok])
            dst.append((nrc * N + ncc)[ok])
            wts.append(np.full(int(ok.sum()), w * CELL))
        return csr_matrix((np.concatenate(wts), (np.concatenate(src), np.concatenate(dst))),
                          shape=(N * N, N * N))

    @staticmethod
    def cell(x, y):
        return (int(np.clip(y // CELL, 0, N - 1)), int(np.clip(x // CELL, 0, N - 1)))

    @staticmethod
    def _index(row, col):
        return row * N + col

    def shortest(self, points):
        """Travel distances (m) between all points, plus what is needed to rebuild paths."""
        idx = [self._index(*self.cell(x, y)) for x, y in points]
        dist, pred = dijkstra(self.graph, directed=True, indices=idx, return_predecessors=True)
        return dist[:, idx], pred, idx

    @staticmethod
    def path_xy(pred, idx, a, b):
        """Waypoints (x, y) of the shortest path from node a to node b."""
        cur, out = idx[b], [idx[b]]
        while cur != idx[a]:
            cur = pred[a][cur]
            if cur < 0:
                break
            out.append(cur)
        return [((c % N + 0.5) * CELL, (c // N + 0.5) * CELL) for c in out[::-1]]


_WORLD = None


def get_world():
    global _WORLD
    if _WORLD is None:
        _WORLD = World()
    return _WORLD


# ---------------------------------------------------------------- scenarios
def make_scenario(seed, n_tasks=20, n_failures=1, n_urgent=3, n_cancel=2,
                  auv_endurance=None, comm_period=None, n_blocked=0):
    """A reproducible mission: initial tasks, urgent tasks that appear later, and events.

    auv_endurance : seconds of operation (driving + working) the underwater vehicle has; it must also
                    keep enough to drive back to the harbor. None = unlimited.
    comm_period   : the underwater vehicle can only receive new orders every comm_period seconds
                    (when it surfaces). None = always connected.
    n_blocked     : number of zones that become impassable during the mission.
    """
    rng = random.Random(seed)
    w = get_world()
    total = n_tasks + n_urgent
    pts = []
    while len(pts) < total:
        x, y = rng.uniform(50, SIZE - 50), rng.uniform(50, SIZE - 50)
        r, c = w.cell(x, y)
        if not w.occ[r, c] and np.isfinite(w.dist0[r * N + c]):
            pts.append((x, y))
    nodes = [DEPOT] + pts
    D, pred, idx = w.shortest(nodes)
    service = [0] + [rng.choice([60, 120, 180]) for _ in range(total)]

    tasks = {k: dict(id=k, x=nodes[k][0], y=nodes[k][1], service=service[k],
                     release=0.0, deadline=None, urgent=False) for k in range(1, total + 1)}
    events = []
    for k in range(n_tasks + 1, total + 1):                  # urgent tasks appear during the mission
        t = rng.uniform(200, 1100)
        tasks[k].update(release=t, urgent=True, deadline=t + rng.uniform(300, 600))
        events.append(dict(t=t, kind='task_added', task=k))
    for k in rng.sample(range(1, n_tasks + 1), n_cancel):    # some initial tasks get cancelled
        events.append(dict(t=rng.uniform(100, 800), kind='task_cancelled', task=k))
    for vid in rng.sample([v['id'] for v in FLEET], n_failures):   # vehicles that fail
        events.append(dict(t=rng.uniform(300, 900), kind='vehicle_failed', vehicle=vid))

    fleet = [dict(v) for v in FLEET]
    for v in fleet:
        if v['id'].startswith('AUV'):
            if auv_endurance:
                v['endurance'] = float(auv_endurance)
            if comm_period:
                v['comm_limited'] = True
    rng2 = random.Random(seed + 10_000)         # separate stream: the base scenario never changes
    if comm_period:
        t = float(comm_period)
        while t <= 7200:
            events.append(dict(t=t, kind='comm_window'))
            t += comm_period
    zones, extra = [], []
    for t_ev in sorted(rng2.uniform(300, 1200) for _ in range(n_blocked)):
        for _ in range(60):                      # find a zone that keeps every task reachable
            wz, hz = rng2.uniform(100, 200), rng2.uniform(100, 200)
            x0 = rng2.uniform(100, SIZE - wz - 100)
            y0 = rng2.uniform(100, SIZE - hz - 100)
            rect = ('rect', x0, y0, x0 + wz, y0 + hz)
            D2, pred2, _ = World(extra + [rect]).shortest(nodes)
            if np.isfinite(D2).all():
                extra.append(rect)
                zones.append(dict(t=t_ev, rect=rect, D=D2, pred=pred2))
                events.append(dict(t=t_ev, kind='zone_blocked', zone=len(zones) - 1))
                break
    events.sort(key=lambda e: e['t'])
    return dict(seed=seed, n_tasks=n_tasks, tasks=tasks, nodes=nodes, D=D, pred=pred, idx=idx,
                service=service, events=events, fleet=fleet, zones=zones)


# ---------------------------------------------------------------- route evaluation
def route_stats(v, route, scn):
    """(finish time, total lateness) when planning vehicle v drives `route` in order."""
    t, pos, late = v['avail_t'], v['node'], 0.0
    D, svc, tasks = scn['D'], scn['service'], scn['tasks']
    for k in route:
        t += D[pos, k] / v['speed']
        dl = tasks[k]['deadline']
        if dl is not None and t > dl:
            late += t - dl
        t += svc[k]
        pos = k
    return t, late


def route_energy(v, route, scn):
    """Energy (seconds of operation) to drive `route` and then return to the harbor."""
    D, svc = scn['D'], scn['service']
    pos, e = v['node'], 0.0
    for k in route:
        e += D[pos, k] / v['speed'] + svc[k]
        pos = k
    return e + D[pos, 0] / v['speed']


# ---------------------------------------------------------------- allocator 1: insertion
def insert_tasks(vehicles, pool, scn, mode):
    """Place the tasks in `pool` into the vehicles' queues by cheapest insertion.

    mode 'auction': sequential single-item auction (min-max variant). Every vehicle bids the time at
                    which IT would finish its own route if it took the task (plus lateness); the
                    lowest bid over all (task, vehicle) pairs wins first. Bidding the finish time
                    (not the extra time) spreads the work instead of loading one vehicle.
    mode 'repair' : tasks in deadline order, each placed where the GLOBAL finishing time plus
                    lateness ends up lowest.
    vehicles: list of dicts with id, node, avail_t, speed, queue.   Returns {vehicle id: queue}.
    """
    queues = {v['id']: list(v['queue']) for v in vehicles}
    if not vehicles:
        return queues
    stats = {v['id']: route_stats(v, queues[v['id']], scn) for v in vehicles}
    tasks = scn['tasks']
    pool = list(pool)
    if mode == 'repair':
        pool.sort(key=lambda k: (tasks[k]['deadline'] is None, tasks[k]['deadline'] or 0.0, k))
    while pool:
        candidates = pool if mode == 'auction' else pool[:1]
        best = None
        for k in candidates:
            for v in vehicles:
                vid, q = v['id'], queues[v['id']]
                others = [stats[o['id']] for o in vehicles if o['id'] != vid]
                others_f = max([s[0] for s in others], default=0.0)
                others_l = sum(s[1] for s in others)
                energy = v.get('energy', INF)
                for pos in range(len(q) + 1):
                    route = q[:pos] + [k] + q[pos:]
                    if energy < INF and route_energy(v, route, scn) > energy:
                        continue                                  # not enough energy to do this and get home
                    f, l = route_stats(v, route, scn)
                    if mode == 'auction':
                        cost = f + LATE_W * l            # bid: "I would finish at this time"
                    else:
                        cost = max(f, others_f) + LATE_W * (l + others_l)
                    key = (cost, f, k, vid, pos)
                    if best is None or key < best:
                        best = key
        if best is None:                                      # nobody has the energy for these tasks
            if mode == 'auction':
                break
            pool.pop(0)                                           # repair: skip this task, try the next
            continue
        _, _, k, vid, pos = best
        queues[vid].insert(pos, k)
        v = next(x for x in vehicles if x['id'] == vid)
        stats[vid] = route_stats(v, queues[vid], scn)
        pool.remove(k)
    return queues


# ---------------------------------------------------------------- allocator 2: OR-Tools
def solve_vrp(vehicles, pending, scn, ms=250):
    """Re-plan all `pending` tasks from the vehicles' current states with OR-Tools routing.

    Minimizes the time the last vehicle finishes; deadlines are soft constraints (lateness is
    penalized). Falls back to the insertion allocator if no solution is found.
    """
    nv = len(vehicles)
    if not pending:
        return {v['id']: [] for v in vehicles}
    if nv == 0:
        return {}
    m = len(pending)
    n_nodes = nv + m + 1
    dummy = n_nodes - 1
    real = [v['node'] for v in vehicles] + list(pending) + [0]       # map solver node -> map node
    svc = [0] * nv + [scn['service'][k] for k in pending] + [0]       # service time at the origin
    D = scn['D']

    manager = pywrapcp.RoutingIndexManager(n_nodes, nv, list(range(nv)), [dummy] * nv)
    routing = pywrapcp.RoutingModel(manager)

    def make_cb(speed):
        def cb(i, j):
            a, b = manager.IndexToNode(i), manager.IndexToNode(j)
            travel = 0.0 if (a == dummy or b == dummy) else D[real[a], real[b]] / speed
            return int(round(travel + svc[a]))
        return cb

    cbs = [routing.RegisterTransitCallback(make_cb(v['speed'])) for v in vehicles]
    for vi, cb in enumerate(cbs):
        routing.SetArcCostEvaluatorOfVehicle(cb, vi)
    routing.AddDimensionWithVehicleTransits(cbs, 0, 10 ** 7, False, 'time')
    time_dim = routing.GetDimensionOrDie('time')
    for vi, v in enumerate(vehicles):
        time_dim.CumulVar(routing.Start(vi)).SetRange(int(v['avail_t']), int(v['avail_t']))
    time_dim.SetGlobalSpanCostCoefficient(100)                       # minimize the last finish time
    for j, k in enumerate(pending):
        dl = scn['tasks'][k]['deadline']
        if dl is not None:
            time_dim.SetCumulVarSoftUpperBound(manager.NodeToIndex(nv + j), int(dl),
                                               int(100 * LATE_W))

    if any(v.get('energy', INF) < INF for v in vehicles):
        def make_ecb(speed):
            def cb(i, j):
                a, b = manager.IndexToNode(i), manager.IndexToNode(j)
                if b == dummy:                                # last task, then back to the harbor
                    return int(round(svc[a] + D[real[a], 0] / speed))
                return int(round(D[real[a], real[b]] / speed + svc[a]))
            return cb
        ecbs = [routing.RegisterTransitCallback(make_ecb(v['speed'])) for v in vehicles]
        caps = [int(min(max(v.get('energy', INF), 0.0), 10 ** 7)) for v in vehicles]
        routing.AddDimensionWithVehicleTransitAndCapacity(ecbs, 0, caps, True, 'energy')
        for j in range(m):                                    # a task may stay undone if nobody can afford it
            routing.AddDisjunction([manager.NodeToIndex(nv + j)], 1_000_000)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(int(ms))
    sol = routing.SolveWithParameters(params)
    if sol is None:
        return insert_tasks([dict(v, queue=[]) for v in vehicles], pending, scn, 'auction')

    out = {}
    for vi, v in enumerate(vehicles):
        idx, route = routing.Start(vi), []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            if nv <= node < nv + m:
                route.append(pending[node - nv])
            idx = sol.Value(routing.NextVar(idx))
        out[v['id']] = route
    return out


def initial_plan(scn, ms=250):
    """OR-Tools plan for the tasks known at time 0 (cached, so every policy starts identically)."""
    if '_initial' not in scn:
        vehicles = [dict(id=v['id'], speed=v['speed'], node=0, avail_t=0.0, queue=[],
                         energy=v.get('endurance', INF)) for v in scn['fleet']]
        pending = [k for k, t in scn['tasks'].items() if t['release'] == 0.0]
        scn['_initial'] = solve_vrp(vehicles, pending, scn, ms)
    return scn['_initial']


# ---------------------------------------------------------------- quick check
if __name__ == '__main__':
    t0 = time.perf_counter()
    w = get_world()
    scn = make_scenario(seed=1)
    print(f'world built in {time.perf_counter() - t0:.2f} s; {len(scn["nodes"]) - 1} tasks, '
          f'{len(scn["events"])} events')
    vehicles = [dict(id=v['id'], speed=v['speed'], node=0, avail_t=0.0, queue=[]) for v in scn['fleet']]
    pending = [k for k, t in scn['tasks'].items() if t['release'] == 0.0]
    for name, fn in [('auction', lambda: insert_tasks(vehicles, pending, scn, 'auction')),
                     ('repair', lambda: insert_tasks(vehicles, pending, scn, 'repair')),
                     ('OR-Tools', lambda: solve_vrp(vehicles, pending, scn, 400))]:
        t0 = time.perf_counter()
        plan = fn()
        ms = (time.perf_counter() - t0) * 1000
        finish = max(route_stats(v, plan[v['id']], scn)[0] for v in vehicles)
        print(f'{name:9s} finish time {finish / 60:5.1f} min   solve {ms:6.0f} ms   '
              + '  '.join(f'{vid}:{len(r)}' for vid, r in plan.items()))
