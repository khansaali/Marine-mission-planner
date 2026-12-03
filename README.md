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
