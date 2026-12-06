"""Step 3 - benchmark the re-tasking policies and make the figures.

  python benchmark.py --n 10             quick run (10 scenarios per failure level)
  python benchmark.py --n 40             the full benchmark
  python benchmark.py --demo 7           map + timeline figures for scenario seed 7
  python benchmark.py --sweep-ms --n 20  solver time limit vs plan quality (full re-solve policy)
  python benchmark.py --replot           redraw the summary figure from results/benchmark_rows.csv
  python benchmark.py --scale --n 10     compute time and plan quality for 10, 20, 40 and 80 tasks

Scenario options for every mode (new in v0.2):
  --auv-endurance 1200   the underwater vehicle can only work this many seconds (it must also get home)
  --comm-period 600      the underwater vehicle only receives new orders every 600 s (when it surfaces)
  --blocked 2            two zones of the map become impassable during the mission
  --tag energy           add a tag to the output file names so runs do not overwrite each other
"""
import argparse
import csv
import math
import os
import statistics as st
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from mission_core import DEPOT, SIZE, get_world, make_scenario
from mission_sim import POLICIES, POLICY_INFO, run_scenario

OUT = 'results'
COLORS = {'none': '#9e9e9e', 'repair': '#1f77b4', 'auction': '#2ca02c', 'resolve': '#d62728'}
VEH_COLORS = {'ASV-1': '#1f77b4', 'ASV-2': '#2ca02c', 'AUV-1': '#9467bd'}


# ------------------------------------------------------------------ statistics
def mean_se(values):
    vals = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return float('nan'), float('nan')
    if len(vals) == 1:
        return vals[0], 0.0
    return st.mean(vals), st.stdev(vals) / math.sqrt(len(vals))


METRICS = [('completed_pct', 'tasks completed (%)'),
           ('urgent_ontime_pct', 'urgent tasks on time (%)'),
           ('makespan_min', 'last completion (min)'),
           ('response_s', 'urgent response (s)'),
           ('replan_ms', 'replanning compute (ms)'),
           ('reassigned', 'task hand-overs'),
           ('wasted', 'cancelled tasks done anyway')]


# ------------------------------------------------------------------ benchmark
def run_benchmark(n, failures, policies, ms, scn_kw=None):
    scn_kw = scn_kw or {}
    rows = []
    total = n * len(failures)
    done = 0
    t0 = time.perf_counter()
    for nf in failures:
        for seed in range(n):
            scn = make_scenario(seed, n_failures=nf, **scn_kw)
            for p in policies:
                _, m = run_scenario(scn, p, ms)
                m['failures'] = nf
                rows.append(m)
            done += 1
            if done % 5 == 0 or done == total:
                el = time.perf_counter() - t0
                print(f'  {done}/{total} scenarios  ({el:.0f} s elapsed, about {el / done * (total - done):.0f} s left)',
                      flush=True)
    return rows


def summarize(rows, failures, policies):
    lines = []
    for nf in failures:
        lines.append(f'\n### {nf} vehicle failure(s)\n')
        lines.append('| policy | ' + ' | '.join(lbl for _, lbl in METRICS) + ' |')
        lines.append('|---|' + '---|' * len(METRICS))
        for p in policies:
            sub = [r for r in rows if r['failures'] == nf and r['policy'] == p]
            cells = []
            for key, _ in METRICS:
                mu, se = mean_se([r[key] for r in sub])
                cells.append('-' if math.isnan(mu) else f'{mu:.1f} ± {se:.1f}')
            lines.append(f'| {p} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def plot_summary(rows, failures, policies, path):
    panels = [('completed_pct', 'Tasks completed (%)'), ('urgent_ontime_pct', 'Urgent tasks on time (%)'),
              ('makespan_min', 'Time of last completion (min)'), ('replan_ms', 'Replanning compute per mission (ms)')]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    width = 0.8 / len(policies)
    for ax, (key, title) in zip(axes, panels):
        for i, p in enumerate(policies):
            mus, ses = [], []
            for nf in failures:
                mu, se = mean_se([r[key] for r in rows if r['failures'] == nf and r['policy'] == p])
                mus.append(0 if math.isnan(mu) else mu)
                ses.append(0 if math.isnan(se) else se)
            x = np.arange(len(failures)) + (i - (len(policies) - 1) / 2) * width
            ax.bar(x, mus, width * 0.92, yerr=ses, color=COLORS[p], label=p, capsize=2)
        ax.set_xticks(range(len(failures)))
        ax.set_xticklabels([f'{nf} failure(s)' for nf in failures])
        ax.set_title(title, fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        if key == 'replan_ms':
            ax.set_yscale('symlog', linthresh=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=9,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle('Re-tasking policies: mean over random scenarios (error bars: standard error)', fontsize=11)
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------ demo figure
def plot_demo(scn, sim, path):
    w = get_world()
    fig, (ax_map, ax_g) = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={'width_ratios': [1, 1.25]})

    # ---- map: executed routes
    ax_map.imshow(w.occ, origin='lower', extent=[0, SIZE, 0, SIZE], cmap='Greys', alpha=0.5)
    for vid, k, depart, arrive, finish, a in sim.segments:
        xy = np.array(w.path_xy(scn['pred'], scn['idx'], a, k))
        ax_map.plot(xy[:, 0], xy[:, 1], color=VEH_COLORS[vid], lw=1.6, alpha=0.85)
    for k, t in scn['tasks'].items():
        st_ = sim.status.get(k, 'pending')
        if st_ == 'done':
            ax_map.plot(t['x'], t['y'], 'o', color='tab:green', ms=6)
        elif st_ == 'cancelled':
            ax_map.plot(t['x'], t['y'], 'x', color='gray', ms=8)
        else:
            ax_map.plot(t['x'], t['y'], 'X', color='tab:red', ms=9)          # never completed
        if t['urgent']:
            ax_map.plot(t['x'], t['y'], '*', color='orange', ms=16, mfc='none', mew=1.5)
        ax_map.annotate(str(k), (t['x'] + 8, t['y'] + 8), fontsize=8)
    ax_map.plot(*DEPOT, 'k*', ms=16)
    for vid, col in VEH_COLORS.items():
        ax_map.plot([], [], color=col, label=vid + (' (failed)' if vid in sim.failed_at else ''))
    ax_map.plot([], [], 'o', color='tab:green', label='completed')
    ax_map.plot([], [], 'X', color='tab:red', label='not completed')
    ax_map.plot([], [], 'x', color='gray', label='cancelled')
    ax_map.plot([], [], '*', color='orange', mfc='none', ms=12, label='urgent (ring)')
    ax_map.legend(fontsize=8, loc='upper right')
    ax_map.set_xlim(0, SIZE)
    ax_map.set_ylim(0, SIZE)
    ax_map.set_aspect('equal')
    ax_map.set_title('Executed routes')

    # ---- timeline: who did what when
    vids = [v['id'] for v in scn['fleet']]
    for row, vid in enumerate(vids):
        end = sim.failed_at.get(vid, float('inf'))
        for v2, k, depart, arrive, finish, a in sim.segments:
            if v2 != vid or depart >= end:
                continue
            fin, arr = min(finish, end), min(arrive, end)
            ax_g.barh(row, (arr - depart) / 60, left=depart / 60, color=VEH_COLORS[vid], alpha=0.35, height=0.55)
            if fin > arr:
                ax_g.barh(row, (fin - arr) / 60, left=arr / 60, color=VEH_COLORS[vid], height=0.55)
                ax_g.text((arr + fin) / 120, row, str(k), ha='center', va='center', color='white', fontsize=8)
        if vid in sim.failed_at:
            ax_g.plot(sim.failed_at[vid] / 60, row, 'rX', ms=14)
    for e in scn['events']:
        col = {'vehicle_failed': 'red', 'task_added': 'orange', 'task_cancelled': 'gray'}[e['kind']]
        ax_g.axvline(e['t'] / 60, color=col, ls='--', lw=1, alpha=0.7)
    ax_g.set_yticks(range(len(vids)))
    ax_g.set_yticklabels(vids)
    ax_g.invert_yaxis()
    ax_g.set_xlabel('time (min)   [light = travelling, dark = working on the task; dashed: red = failure, orange = urgent task, grey = cancellation]')
    ax_g.set_title(f'Timeline ({sim.policy})')
    ax_g.grid(axis='x', alpha=0.3)
    m = sim.metrics()
    fig.suptitle(f'Scenario seed {scn["seed"]}, policy "{sim.policy}": {m["completed_pct"]:.0f}% completed, '
                 f'{m["urgent_ontime_pct"]:.0f}% of urgent tasks on time, last completion {m["makespan_min"]:.0f} min',
                 fontsize=12)
    fig.savefig(path, dpi=100, bbox_inches='tight')
    plt.close(fig)


def demo(seed, failures, policies, ms, scn_kw=None):
    scn = make_scenario(seed, n_failures=failures, **(scn_kw or {}))
    for p in policies:
        sim, m = run_scenario(scn, p, ms)
        path = os.path.join(OUT, f'demo_seed{seed}_{p}.png')
        plot_demo(scn, sim, path)
        print(f'{p:8s} completed {m["completed_pct"]:5.1f}%  urgent on time {m["urgent_ontime_pct"]:5.1f}%  '
              f'last completion {m["makespan_min"]:5.1f} min  -> {path}')
        if p == policies[-1]:
            print(f'\nevent log ({p}):')
            for t, text in sim.log:
                print(f'  t={t:6.0f} s  {text}')


# ------------------------------------------------------------------ solver time vs quality
def sweep_ms(n, limits, scn_kw=None):
    print('full re-solve, 1 failure: solver time limit vs plan quality')
    print('| time limit (ms) | tasks completed (%) | urgent on time (%) | last completion (min) | compute per mission (ms) |')
    print('|---|---|---|---|---|')
    for ms in limits:
        rows = []
        for seed in range(n):
            scn = make_scenario(seed, n_failures=1, **(scn_kw or {}))
            _, m = run_scenario(scn, 'resolve', ms)
            rows.append(m)
        cells = [f'{mean_se([r[k] for r in rows])[0]:.1f}' for k in
                 ('completed_pct', 'urgent_ontime_pct', 'makespan_min', 'replan_ms')]
        print(f'| {ms} | ' + ' | '.join(cells) + ' |', flush=True)


# ------------------------------------------------------------------ scale experiment
def scale_experiment(n, sizes, policies, ms, scn_kw=None, tag=''):
    """How do compute time and plan quality change with the number of tasks? (1 vehicle failure)"""
    lines = ['| tasks | policy | tasks completed (%) | last completion (min) | replanning compute (ms) | task hand-overs |',
             '|---|---|---|---|---|---|']
    print(lines[0])
    print(lines[1])
    for size in sizes:
        for p in policies:
            rows = []
            for seed in range(n):
                scn = make_scenario(seed, n_tasks=size, n_failures=1, **(scn_kw or {}))
                _, m = run_scenario(scn, p, ms)
                rows.append(m)
            cells = []
            for key in ('completed_pct', 'makespan_min', 'replan_ms', 'reassigned'):
                mu, se = mean_se([r[key] for r in rows])
                cells.append(f'{mu:.1f} ± {se:.1f}')
            line = f'| {size} | {p} | ' + ' | '.join(cells) + ' |'
            lines.append(line)
            print(line, flush=True)
    with open(os.path.join(OUT, f'scale_summary{tag}.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ------------------------------------------------------------------ main
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=10, help='scenarios per failure level')
    ap.add_argument('--failures', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--policies', nargs='+', default=POLICIES, choices=POLICIES)
    ap.add_argument('--ms', type=int, default=300, help='solver time limit per re-solve (ms)')
    ap.add_argument('--demo', type=int, default=None, help='make map and timeline figures for this seed')
    ap.add_argument('--sweep-ms', action='store_true')
    ap.add_argument('--replot', action='store_true')
    ap.add_argument('--scale', action='store_true', help='compute time and quality versus number of tasks')
    ap.add_argument('--sizes', type=int, nargs='+', default=[10, 20, 40, 80])
    ap.add_argument('--tasks', type=int, default=20, help='number of initial tasks')
    ap.add_argument('--auv-endurance', type=float, default=None)
    ap.add_argument('--comm-period', type=float, default=None)
    ap.add_argument('--blocked', type=int, default=0)
    ap.add_argument('--tag', default='', help='added to the output file names, for example energy')
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    get_world()
    scn_kw = dict(n_tasks=a.tasks, auv_endurance=a.auv_endurance, comm_period=a.comm_period,
                  n_blocked=a.blocked)
    tag = f'_{a.tag}' if a.tag else ''
    rows_csv = os.path.join(OUT, f'benchmark_rows{tag}.csv')
    summary_md = os.path.join(OUT, f'benchmark_summary{tag}.md')
    summary_png = os.path.join(OUT, f'benchmark_summary{tag}.png')
    if a.demo is not None:
        demo(a.demo, a.failures[0] if len(a.failures) == 1 else 1, a.policies, a.ms, scn_kw)
    elif a.replot:
        rows = list(csv.DictReader(open(rows_csv)))
        for r in rows:
            for key, val in r.items():
                if key != 'policy':
                    r[key] = float(val)
            r['failures'] = int(r['failures'])
        fl = sorted({r['failures'] for r in rows})
        pol = [p for p in POLICIES if any(r['policy'] == p for r in rows)]
        plot_summary(rows, fl, pol, summary_png)
        print('redrawn', summary_png)
    elif a.scale:
        kw = {k: v for k, v in scn_kw.items() if k != 'n_tasks'}
        scale_experiment(a.n, a.sizes, a.policies, a.ms, kw, tag)
    elif a.sweep_ms:
        sweep_ms(a.n, [50, 150, 400, 1000], scn_kw)
    else:
        print('policies:')
        for p in a.policies:
            print(f'  {p:8s} {POLICY_INFO[p]}')
        print('scenario options:', {k: v for k, v in scn_kw.items() if v not in (None, 0)} or 'defaults')
        rows = run_benchmark(a.n, a.failures, a.policies, a.ms, scn_kw)
        with open(rows_csv, 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        table = summarize(rows, a.failures, a.policies)
        with open(summary_md, 'w') as f:
            f.write(table + '\n')
        print(table)
        plot_summary(rows, a.failures, a.policies, summary_png)
        print(f'\nsaved {rows_csv}, {summary_md}, {summary_png}')
