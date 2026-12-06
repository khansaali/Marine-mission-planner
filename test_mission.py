"""Simple tests for the mission planner. Run:   python test_mission.py
No extra libraries are needed. Each test prints PASS or the reason it failed.
"""
import traceback

import numpy as np

from mission_core import INF, insert_tasks, make_scenario, route_energy
from mission_sim import run_scenario

MS = 100          # short solver time keeps the tests quick


def test_scenarios_are_reproducible():
    a, b = make_scenario(3), make_scenario(3)
    assert np.allclose(a['D'], b['D'])
    assert a['events'] == b['events']


def test_blocked_zones_keep_every_task_reachable():
    scn = make_scenario(4, n_blocked=2)
    assert len(scn['zones']) == 2
    for z in scn['zones']:
        assert np.isfinite(z['D']).all()


def test_insertion_respects_energy():
    scn = make_scenario(1)
    vehicles = [dict(id='V', speed=1.5, node=0, avail_t=0.0, queue=[], energy=600.0)]
    pool = [k for k, t in scn['tasks'].items() if t['release'] == 0.0]
    for mode in ('repair', 'auction'):
        queues = insert_tasks(vehicles, pool, scn, mode)
        route = queues['V']
        assert route_energy(vehicles[0], route, scn) <= 600.0 + 1e-6, mode
        assert len(route) < len(pool), 'with this little energy some tasks must stay unassigned'


def test_energy_is_never_exceeded_in_a_mission():
    for seed in range(3):
        scn = make_scenario(seed, n_failures=1, auv_endurance=1200)
        for policy in ('none', 'repair', 'auction', 'resolve'):
            sim, _ = run_scenario(scn, policy, MS)
            auv = sim.veh['AUV-1']
            home = scn['D'][auv['node'], 0] / auv['speed']
            assert auv['used'] + home <= 1200 + 1.0, (seed, policy, auv['used'], home)


def test_underwater_vehicle_only_receives_orders_at_surfacing_times():
    delivered = []
    for seed in range(8):                      # in some scenarios it never gets a new order after the start
        scn = make_scenario(seed, n_failures=0, comm_period=600)
        sim, _ = run_scenario(scn, 'resolve', MS)
        delivered += [t for t, text in sim.log if 'surfaces' in text]
    assert delivered, 'expected at least one delivery after the start in 8 scenarios'
    for t in delivered:
        assert abs(t / 600 - round(t / 600)) < 1e-6, t


def test_cancelled_task_in_out_of_contact_queue_is_counted_as_wasted():
    total = 0
    for seed in range(12):
        scn = make_scenario(seed, n_failures=0, comm_period=900)
        sim, m = run_scenario(scn, 'repair', MS)
        total += m['wasted']
    assert total > 0, 'with long gaps between surfacings some cancelled work should still be done'


def test_no_re_tasking_loses_tasks_but_re_tasking_does_not():
    lost_none, lost_repair = 0, 0
    for seed in range(4):
        scn = make_scenario(seed, n_failures=1)
        lost_none += run_scenario(scn, 'none', MS)[1]['lost']
        lost_repair += run_scenario(scn, 'repair', MS)[1]['lost']
    assert lost_none > 0 and lost_repair == 0, (lost_none, lost_repair)


def test_every_task_is_done_at_most_once():
    for policy in ('repair', 'auction', 'resolve'):
        scn = make_scenario(5, n_failures=1, comm_period=600, n_blocked=1)
        sim, _ = run_scenario(scn, policy, MS)
        done = [k for k, s in sim.status.items() if s == 'done']
        started = [seg[1] for seg in sim.segments]
        assert len(done) == len(set(done))
        assert all(started.count(k) <= 2 for k in set(started))      # a lost task may be restarted once


TESTS = [v for k, v in sorted(globals().items()) if k.startswith('test_')]

if __name__ == '__main__':
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print(f'PASS  {fn.__name__}')
        except Exception:
            failed += 1
            print(f'FAIL  {fn.__name__}')
            traceback.print_exc()
    print(f'\n{len(TESTS) - failed} of {len(TESTS)} tests passed')
    raise SystemExit(1 if failed else 0)
