# Marine-mission-planner
2 ASVs fast and 1 UAV slow
Greedy: makespan 26.1 min, total distance 6624 m
  ASV-1: [3, 8, 2, 7]  (23.0 min)
  ASV-2: [10, 1, 6, 5]  (18.7 min)
  AUV-1: [4, 9]  (26.1 min)

OR-Tools: makespan 20.4 min, total distance 5269 m
  ASV-1: [7, 5, 6, 9]  (20.4 min)
  ASV-2: [10, 8, 2, 1]  (20.4 min)
  AUV-1: [4, 3]  (11.9 min)
 vehicle | 3.0 m/s |
| ASV-2 | Surface vehicle | 3.0 m/s |
| AUV-1 | Underwater vehicle | 1.5 m/s |

# Marine Mission Planner
### Dynamic Task Allocation and Re-Planning for Heterogeneous Autonomous Marine Vehicles

A simulation-based framework for coordinating heterogeneous autonomous marine vehicles using optimisation-based task allocation, route planning and dynamic re-tasking.

## Overview

The project models a fleet of:
- Two Autonomous Surface Vehicles (ASVs)
- One Autonomous Underwater Vehicle (AUV)

It investigates how autonomous marine fleets can allocate tasks, optimise routes and adapt to unexpected mission events, including vehicle failures, urgent task arrivals and task cancellations.

## Methodology

**Initial planning**
- Greedy task allocation.
- Google OR-Tools-based route optimisation.

**Dynamic re-tasking**

Four strategies are implemented:
- `none`: No task reassignment.
- `repair`: Local task reassignment.
- `auction`: Bid-based task allocation.
- `resolve`: Complete re-optimisation of remaining tasks.

## Experimental Results

### 1. Greedy vs OR-Tools

| Metric | Greedy | OR-Tools |
|---|---:|---:|
| Makespan | 26.1 min | 20.4 min |
| Total distance | 6624 m | 5269 m |

OR-Tools reduced makespan by approximately **21.8%** and travel distance by **20.5%**.

### 2. Solver Time Limit vs Mission Performance

Experiment conducted using the `resolve` policy under one vehicle failure.

| Time limit | Tasks completed | Urgent on time | Makespan |
|---:|---:|---:|---:|
| 50 ms | 100% | 76.7% | 40.9 min |
| 150 ms | 100% | 75.0% | 40.0 min |
| 400 ms | 100% | 71.7% | 39.4 min |
| 1000 ms | 100% | 73.3% | 39.3 min |

# Marine Mission Planner: re-planning a fleet when things go wrong (simulation)

A simulation that asks: **when something goes wrong mid-mission, how should a fleet of vehicles change its plan?** Everything is simulated; times are simulated time unless marked "ms" (real computer time).

## Scenario
- **Map:** 1 km x 1 km sea with islands and shallow zones; travel distances are shortest paths around them.
- **Fleet:** three vehicles starting at the harbor: two fast surface vehicles (3 m/s) and one slower underwater vehicle (1.5 m/s).
- **Tasks:** about 20 points to visit (1 to 3 minutes of work each).
- **Events:** vehicle failures (0, 1 or 2), 3 urgent tasks with deadlines, 2 cancellations.

## Policies compared
| Policy | In plain words |
|---|---|
| `none` | Never re-plan; a failed vehicle's tasks and new tasks are lost. |
| `repair` | Put each orphaned or new task into the best slot of the remaining schedules. |
| `auction` | Each vehicle bids the time it would finish with the task; lowest bid wins. |
| `resolve` | Re-plan everything not yet started with OR-Tools vehicle routing after every event. |

## Options added in v0.2
| Option | Effect |
|---|---|
| `--auv-endurance 1200` | The underwater vehicle can work this many seconds (driving + working) and must keep enough to get home. Tasks nobody can afford stay undone. |
| `--comm-period 600` | The underwater vehicle only receives new orders every 600 s (surfacing). Cancelled orders it already holds are still carried out (counted as "cancelled tasks done anyway"). |
| `--blocked 2` | Two zones become impassable during the mission; travel costs change (only `resolve` re-plans for this). |
| `--tag name` | Adds a tag to output file names so experiments do not overwrite each other. |

## How to run
Install: `pip install ortools scipy numpy matplotlib` (use your virtual environment's Python).
```bash
python test_mission.py                      # 8 tests
python mission_core.py                      # quick check of map and allocators
python mission_sim.py                       # one scenario, all policies, event log
python benchmark.py --n 40                  # main benchmark (40 random scenarios per failure level)
python benchmark.py --n 40 --auv-endurance 1200 --tag energy
python benchmark.py --n 40 --comm-period 600 --tag comm
python benchmark.py --n 40 --blocked 2 --tag zones
python benchmark.py --scale --n 10          # compute time and quality for 10, 20, 40, 80 tasks
python benchmark.py --sweep-ms --n 20       # solver time limit versus plan quality
python benchmark.py --demo 1 --failures 1 --policies none resolve   # map and timeline figure
```
Results go to `results/`.

## What the numbers mean
- **n = 40:** each experiment averages 40 random missions per failure level; error bars are standard errors.
- **Tasks completed (%)**, **urgent on time (%)** (started before the deadline), **last completion (min)** (lower is better).
- **Replanning compute (ms)** is real computer time; **task hand-overs** counts tasks that changed vehicle.

## Results
Paste the tables from `results/*.md` and show the figures here, with a short finding for each experiment.
**[Report only what your own runs show.]**

## Limitations
- Simulation only, one map, constant speeds; a failed vehicle disappears instantly.
- A vehicle that has started a task is committed to it.
- Energy is seconds of operation; the return trip is reserved but not simulated. No risk model or predictive platform model yet.
- Communication is modelled as instant delivery at fixed surfacing times.
- OR-Tools stops on a time limit, so results vary slightly between runs and machines.

## Files
`mission_core.py` (map, costs, scenarios, allocators), `mission_sim.py` (simulator and policies), `benchmark.py` (experiments and figures), `test_mission.py` (tests).
The results demonstrate a trade-off between computational cost and mission performance. Increasing the solver budget reduced final completion time but did not consistently improve urgent-task performance.

*Note: Urgent-task performance measures whether a task starts before its deadline. Computational cost is accumulated replanning time per simulation run.*

## Visualisations

![Vehicle routes](week1_routes.png)

![Benchmark results](benchmark_summary.png)

![Dynamic mission execution](demo_seed1_resolve.png)

## Technologies

- Python
- Google OR-Tools
- NumPy
- SciPy
- Matplotlib

## Installation

```bash
git clone https://github.com/khansaali/Marine-mission-planner.git
cd Marine-mission-planner

pip install numpy scipy matplotlib ortools
```

## Running Experiments

```bash
# Mission simulation
python mission_sim.py

# Benchmark all re-tasking policies
python benchmark.py --n 40

# Solver time-limit experiment
python benchmark.py --sweep-ms --n 40

# Generate demonstration
python benchmark.py --demo 7

# Regenerate figures
python benchmark.py --replot
```

## Future Work

- Energy-aware mission planning.
- Communication-aware multi-agent coordination.
- Predictive vehicle performance models.
- Improved urgent-task prioritisation.
- Robust and computationally efficient re-planning.
- Validation on real marine robotic platforms.

## Author

**Khansa Ali**

MSc Electrical Engineering | Autonomous Robotics | Mission Planning

[GitHub](https://github.com/khansaali)

---

*Independent research project exploring optimisation-based mission planning and adaptive autonomy for heterogeneous marine robotic systems.*
