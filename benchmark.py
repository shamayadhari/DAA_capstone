"""
benchmark.py  --  Phase 4: performance testing
==============================================
Measures runtime (median of 3 runs) of each major step for growing input sizes
and writes charts to outputs/charts/ and raw numbers to outputs/benchmark.csv
    python benchmark.py
"""
import csv
import os
import random
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_gen import generate_dataset, make_parcel
from graph import generate_graph
from knapsack import knapsack_dp
from planner import build_distance_matrix, plan_trip
from sorting import insertion_sort, merge_sort, quick_sort
from tsp import nearest_neighbor, two_opt

CH = "outputs/charts"
os.makedirs(CH, exist_ok=True)
ROWS = []


def timeit(fn, reps=3):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def parcels(n, seed=1):
    rng = random.Random(seed)
    return [make_parcel(i + 1, rng.randint(1, 50), rng) for i in range(n)]


def line_chart(xs, series, title, xlabel, fname, logy=False):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, ys in series.items():
        ax.plot(xs, [y * 1000 for y in ys], marker="o", label=label)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("runtime (ms)")
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(f"{CH}/{fname}", dpi=130); plt.close(fig)


def bench_sorting():
    sizes = [100, 500, 1000, 2000, 4000]
    res = {"insertion sort": [], "quick sort": [], "merge sort": [], "Python sorted()": []}
    for n in sizes:
        ps = parcels(n)
        res["insertion sort"].append(timeit(lambda: insertion_sort(ps)))
        res["quick sort"].append(timeit(lambda: quick_sort(ps)))
        res["merge sort"].append(timeit(lambda: merge_sort(ps)))
        res["Python sorted()"].append(timeit(lambda: sorted(ps, key=lambda p: (p["deadline_hr"], -p["priority"]))))
    for k, v in res.items():
        for n, t in zip(sizes, v):
            ROWS.append(("sorting", k, n, t))
    line_chart(sizes, res, "Sorting parcels: runtime vs number of parcels", "parcels (n)", "sorting.png")


def bench_knapsack():
    sizes, cap = [50, 100, 200, 400, 800], 100
    t1 = [timeit(lambda: knapsack_dp(parcels(n), cap)) for n in sizes]
    caps, n = [50, 100, 200, 400, 800], 200
    t2 = [timeit(lambda: knapsack_dp(parcels(n), c)) for c in caps]
    for n_, t in zip(sizes, t1): ROWS.append(("knapsack", "vary n (W=100)", n_, t))
    for c, t in zip(caps, t2): ROWS.append(("knapsack", "vary W (n=200)", c, t))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(sizes, [x * 1000 for x in t1], "o-"); ax[0].set_title("Knapsack DP: vary n (W=100)")
    ax[1].plot(caps, [x * 1000 for x in t2], "o-", color="tab:green"); ax[1].set_title("Knapsack DP: vary W (n=200)")
    ax[0].set_xlabel("parcels n"); ax[1].set_xlabel("capacity W (kg)")
    for a in ax: a.set_ylabel("runtime (ms)"); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{CH}/knapsack.png", dpi=130); plt.close(fig)


def bench_graph():
    sizes = [100, 250, 500, 1000, 1500]
    single, allpairs = [], []
    for v in sizes:
        g, _ = generate_graph(v, seed=3)
        stops = list(range(0, 25))
        single.append(timeit(lambda: g.dijkstra(0)))
        allpairs.append(timeit(lambda: build_distance_matrix(g, stops), reps=1))
    for v, a, b in zip(sizes, single, allpairs):
        ROWS.append(("dijkstra", "single source", v, a)); ROWS.append(("dijkstra", "25-stop matrix", v, b))
    line_chart(sizes, {"one Dijkstra run": single, "distance matrix for 25 stops": allpairs},
               "Dijkstra: runtime vs graph size", "graph nodes (V)", "dijkstra.png")


def bench_tsp():
    g, _ = generate_graph(300, seed=4)
    ks = [5, 10, 20, 40, 80]
    nn_t, opt_t, nn_len, opt_len = [], [], [], []
    for k in ks:
        stops = list(range(1, k + 1))
        dist, _ = build_distance_matrix(g, [0] + stops)
        nn_t.append(timeit(lambda: nearest_neighbor(dist, 0, stops)))
        order, L = nearest_neighbor(dist, 0, stops)
        opt_t.append(timeit(lambda: two_opt(dist, order), reps=1))
        nn_len.append(L); opt_len.append(two_opt(dist, order)[1])
    for k, a, b, l1, l2 in zip(ks, nn_t, opt_t, nn_len, opt_len):
        ROWS.append(("tsp", "nearest neighbour", k, a)); ROWS.append(("tsp", "NN + 2-opt", k, b))
        ROWS.append(("tsp_length_km", "nearest neighbour", k, l1)); ROWS.append(("tsp_length_km", "NN + 2-opt", k, l2))
    line_chart(ks, {"nearest neighbour": nn_t, "NN + 2-opt (improvement)": opt_t},
               "TSP: runtime vs number of stops", "stops (k)", "tsp_runtime.png", logy=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ks, nn_len, "o-", label="nearest neighbour"); ax.plot(ks, opt_len, "s-", label="NN + 2-opt")
    ax.set_title("Route length: NN vs NN + 2-opt"); ax.set_xlabel("stops (k)"); ax.set_ylabel("km")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(f"{CH}/tsp_length.png", dpi=130); plt.close(fig)
    return ks, nn_len, opt_len


def bench_pipeline():
    cases = [("small", 12, 9, 40), ("medium", 60, 31, 80), ("large", 300, 101, 150), ("x-large", 1000, 301, 300)]
    names, parts = [], {"sort": [], "knapsack": [], "dijkstra": [], "tsp": []}
    for name, n, v, cap in cases:
        g, _, ps = generate_dataset(n, v, seed=7)
        runs = [plan_trip(g, ps, 0, cap)["timings"] for _ in range(3)]
        names.append(f"{name}\n({n} parcels)")
        for k in parts:
            m = statistics.median(r[k] for r in runs)
            parts[k].append(m * 1000); ROWS.append(("pipeline_trip1", k, n, m))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = [0] * len(names)
    for k, vals in parts.items():
        ax.bar(names, vals, bottom=bottom, label=k)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("runtime of first trip (ms)"); ax.set_title("Where does the time go? (one trip)")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{CH}/pipeline_breakdown.png", dpi=130); plt.close(fig)
    return names, parts


if __name__ == "__main__":
    print("benchmarking sorting ...");   bench_sorting()
    print("benchmarking knapsack ...");  bench_knapsack()
    print("benchmarking dijkstra ...");  bench_graph()
    print("benchmarking tsp ...");       ks, a, b = bench_tsp()
    print("benchmarking pipeline ...");  names, parts = bench_pipeline()
    with open("outputs/benchmark.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["component", "variant", "size", "value(sec or km)"]); w.writerows(ROWS)
    print("\nRoute length NN vs NN+2opt (km):")
    for k, x, y in zip(ks, a, b):
        print(f"  k={k:<3} NN={x:8.1f}  2-opt={y:8.1f}  saving={100*(x-y)/x:4.1f}%")
    print("\nOne-trip pipeline timings (ms):")
    for i, n in enumerate(names):
        print("  " + n.replace("\n", " ").ljust(24) + "  ".join(f"{k}={parts[k][i]:.2f}" for k in parts))
    print("\ncharts ->", CH)
