# Mini-Courier Planner
Capstone — Design & Analysis of Algorithms (ETCCDA302), K.R. Mangalam University

Given parcels and delivery points, the program builds a **prioritised parcel list → optimal van load → shortest-path road distances → ordered delivery route**, and benchmarks every step.

| Step | Algorithm | File | Complexity |
|---|---|---|---|
| Prioritise parcels | Merge sort (vs insertion, quick) | `sorting.py` | O(n log n) |
| Choose parcels for a trip | 0/1 Knapsack, Dynamic Programming | `knapsack.py` | O(n·W) |
| Shortest paths | Dijkstra (binary heap) | `graph.py` | O((V+E) log V) |
| Route order | Nearest-Neighbour TSP (+ optional 2-opt) | `tsp.py` | O(k²) |

## Run (Python 3.9+, only `matplotlib` needed)
```
pip install matplotlib
python main.py                                         # small demo
python main.py --data data/medium.json --capacity 80
python main.py --data data/large.json  --capacity 150 --two-opt
python tests.py                                        # correctness checks
python benchmark.py                                    # runtime charts -> outputs/charts
python data_gen.py                                     # regenerate sample datasets
```

## Folder
```
main.py planner.py sorting.py knapsack.py graph.py tsp.py data_gen.py
tests.py benchmark.py
data/      small.json medium.json large.json
outputs/   run_*.txt (execution traces)  route_*.png  charts/*.png  benchmark.csv
docs/      Capstone_Report.docx
```
