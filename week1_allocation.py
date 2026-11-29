import heapq
import math
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

# ---------- 1. Operating area (meters) ----------
SIZE = 1000.0            # 1 km x 1 km
CELL = 10.0              # grid resolution, m
N = int(SIZE / CELL)     # 100 x 100 cells
MARGIN = 20.0            # safety margin around obstacles, m
DEPOT = (60.0, 60.0)     # harbor

# ('circle', cx, cy, r) = island | ('rect', x0, y0, x1, y1) = shoal / restricted zone
OBSTACLES = [
    ('circle', 350, 400, 90),
    ('circle', 700, 650, 70),
    ('rect', 450, 150, 600, 300),
    ('rect', 150, 700, 300, 850),
]

VEHICLES = [
    {'id': 'ASV-1', 'speed': 3.0},   # m/s
    {'id': 'ASV-2', 'speed': 3.0},
    {'id': 'AUV-1', 'speed': 1.5},
]
N_TASKS = 10


def build_grid():
    occ = np.zeros((N, N), bool)                 # occ[row, col], row = y index
    ys, xs = np.mgrid[0:N, 0:N]
    cx, cy = (xs + 0.5) * CELL, (ys + 0.5) * CELL
    for o in OBSTACLES:
        if o[0] == 'circle':
            _, ox, oy, r = o
            occ |= np.hypot(cx - ox, cy - oy) <= r + MARGIN
        else:
            _, x0, y0, x1, y1 = o
            occ |= ((cx >= x0 - MARGIN) & (cx <= x1 + MARGIN) &
                    (cy >= y0 - MARGIN) & (cy <= y1 + MARGIN))
    return occ


def to_cell(x, y):
    return int(y // CELL), int(x // CELL)        # (row, col)


def to_xy(cell):
    return (cell[1] + 0.5) * CELL, (cell[0] + 0.5) * CELL


# ---------- 2. Path planning: true travel distances ----------
S2 = math.sqrt(2)
MOVES = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
         (-1, -1, S2), (-1, 1, S2), (1, -1, S2), (1, 1, S2)]


def dijkstra(occ, src):
    dist = np.full((N, N), np.inf)
    parent = {}
    dist[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, (r, c) = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        for dr, dc, w in MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < N and 0 <= nc < N) or occ[nr, nc]:
                continue
            if dr and dc and (occ[r + dr, c] or occ[r, c + dc]):
                continue                           # no cutting corners through obstacles
            nd = d + w * CELL
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                parent[(nr, nc)] = (r, c)
                heapq.heappush(pq, (nd, (nr, nc)))
    return dist, parent


def path_cells(parent, src, dst):
    p = [dst]
    while p[-1] != src:
        p.append(parent[p[-1]])
    return p[::-1]


def build_cost_matrix(occ, nodes):
    cells = [to_cell(x, y) for x, y in nodes]
    D = np.zeros((len(nodes), len(nodes)))
    parents = []
    for i, src in enumerate(cells):
        dist, parent = dijkstra(occ, src)
        parents.append(parent)
        for j, dst in enumerate(cells):
            D[i, j] = dist[dst]
    return D, cells, parents


def make_tasks(occ, dist_from_depot):
    tasks = []
    while len(tasks) < N_TASKS:
        x, y = random.uniform(50, SIZE - 50), random.uniform(50, SIZE - 50)
        r, c = to_cell(x, y)
        if not occ[r, c] and np.isfinite(dist_from_depot[r, c]):
            tasks.append({'id': len(tasks) + 1, 'x': x, 'y': y,
                          'service': random.choice([60, 120, 180])})   # seconds
    return tasks


# ---------- 3. Allocators ----------
def greedy(D, service, speeds):
    """Repeatedly give the next task to whichever vehicle can reach one earliest."""
    nv, n = len(speeds), len(service)
    clock, pos = [0.0] * nv, [0] * nv
    routes = [[] for _ in range(nv)]
    todo = set(range(1, n))
    while todo:
        best = None
        for v in range(nv):
            for t in todo:
                arrive = clock[v] + D[pos[v], t] / speeds[v]
                if best is None or arrive < best[0]:
                    best = (arrive, v, t)
        arrive, v, t = best
        clock[v] = arrive + service[t]
        pos[v] = t
        routes[v].append(t)
        todo.remove(t)
    return routes


def solve_vrp(D, service, speeds, seconds=5):
    """OR-Tools vehicle routing: minimize the finishing time of the slowest vehicle."""
    n, nv = len(service), len(speeds)
    manager = pywrapcp.RoutingIndexManager(n, nv, 0)
    routing = pywrapcp.RoutingModel(manager)

    def make_cb(v):
        def cb(i, j):
            a, b = manager.IndexToNode(i), manager.IndexToNode(j)
            return int(D[a, b] / speeds[v] + service[a])
        return cb

    idxs = [routing.RegisterTransitCallback(make_cb(v)) for v in range(nv)]
    for v, idx in enumerate(idxs):
        routing.SetArcCostEvaluatorOfVehicle(idx, v)
    routing.AddDimensionWithVehicleTransits(idxs, 0, 10 ** 6, True, 'time')
    routing.GetDimensionOrDie('time').SetGlobalSpanCostCoefficient(100)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.seconds = seconds
    sol = routing.SolveWithParameters(params)
    if sol is None:
        raise RuntimeError('OR-Tools found no solution')

    routes = []
    for v in range(nv):
        idx, r = routing.Start(v), []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            if node != 0:
                r.append(node)
            idx = sol.Value(routing.NextVar(idx))
        routes.append(r)
    return routes


# ---------- 4. Evaluation and plotting ----------
def evaluate(routes, D, service, speeds):
    times, dists = [], []
    for v, route in enumerate(routes):
        t = d = 0.0
        pos = 0
        for node in route + [0]:                   # return to harbor at the end
            d += D[pos, node]
            t += D[pos, node] / speeds[v] + service[node]
            pos = node
        times.append(t)
        dists.append(d)
    return max(times), sum(dists), times


def plot(ax, title, routes, occ, cells, parents, tasks):
    ax.imshow(occ, origin='lower', extent=[0, SIZE, 0, SIZE], cmap='Greys', alpha=0.5)
    colors = ['tab:blue', 'tab:green', 'tab:red', 'tab:purple']
    for v, route in enumerate(routes):
        seq = [0] + route + [0]
        for a, b in zip(seq[:-1], seq[1:]):
            xy = np.array([to_xy(c) for c in path_cells(parents[a], cells[a], cells[b])])
            ax.plot(xy[:, 0], xy[:, 1], color=colors[v], lw=1.5,
                    label=VEHICLES[v]['id'] if a == 0 else None)
    for t in tasks:
        ax.plot(t['x'], t['y'], 'ko', ms=4)
        ax.annotate(str(t['id']), (t['x'] + 8, t['y'] + 8), fontsize=9)
    ax.plot(*DEPOT, 'g*', ms=16)
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.legend(loc='upper right', fontsize=8)


def main():
    random.seed(3)
    occ = build_grid()
    dist0, _ = dijkstra(occ, to_cell(*DEPOT))
    tasks = make_tasks(occ, dist0)
    nodes = [DEPOT] + [(t['x'], t['y']) for t in tasks]
    service = [0] + [t['service'] for t in tasks]
    speeds = [v['speed'] for v in VEHICLES]
    D, cells, parents = build_cost_matrix(occ, nodes)

    results = [('Greedy', greedy(D, service, speeds)),
               ('OR-Tools', solve_vrp(D, service, speeds))]

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, (name, routes) in zip(axes, results):
        makespan, dist, times = evaluate(routes, D, service, speeds)
        print(f'\n{name}: makespan {makespan / 60:.1f} min, total distance {dist:.0f} m')
        for v, route in enumerate(routes):
            print(f'  {VEHICLES[v]["id"]}: {route}  ({times[v] / 60:.1f} min)')
        plot(ax, f'{name}: {makespan / 60:.1f} min', routes, occ, cells, parents, tasks)
    fig.savefig('week1_routes.png', dpi=90, bbox_inches='tight')
    print('\nsaved week1_routes.png')


if __name__ == '__main__':
    main()