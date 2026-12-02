"""
main.py  --  Mini-Courier Planner (command line demo)

    python main.py                                  # small dataset, 40 kg van
    python main.py --data data/medium.json --capacity 80
    python main.py --data data/large.json --capacity 150 --two-opt
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_gen import load_dataset
from knapsack import format_dp_table, knapsack_greedy
from planner import plan_all_trips


def show_table(parcels, title):
    print(f"\n{title}")
    print(f"{'ID':<6}{'Cust':>5}{'Kg':>4}{'Pri':>4}{'DL(h)':>6}{'Value':>6}")
    for p in parcels:
        print(f"{p['id']:<6}{p['customer']:>5}{p['weight_kg']:>4}{p['priority']:>4}"
              f"{p['deadline_hr']:>6}{p['value']:>6}")


def draw_route(coords, graph, trip, depot, path, title):
    fig, ax = plt.subplots(figsize=(7, 7))
    for u, v, _ in graph.edges():
        ax.plot(*zip(coords[u], coords[v]), color="#cccccc", lw=0.7, zorder=1)
    xs = [coords[n][0] for n in trip["full_path"]]
    ys = [coords[n][1] for n in trip["full_path"]]
    ax.plot(xs, ys, color="tab:blue", lw=2, zorder=2, label="road path")
    for i, s in enumerate(trip["order"][1:-1], 1):
        ax.scatter(*coords[s], color="tab:orange", s=70, zorder=3)
        ax.annotate(str(i), coords[s], textcoords="offset points", xytext=(6, 6), fontsize=10)
    ax.scatter(*coords[depot], color="red", marker="s", s=110, zorder=4, label="depot")
    ax.set_title(title); ax.set_xlabel("km"); ax.set_ylabel("km"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Mini-Courier Planner")
    ap.add_argument("--data", default="data/small.json")
    ap.add_argument("--capacity", type=int, default=40, help="van capacity in kg")
    ap.add_argument("--two-opt", action="store_true", help="improve route with 2-opt")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    graph, coords, parcels, depot = load_dataset(a.data)
    name = os.path.splitext(os.path.basename(a.data))[0]

    print("=" * 66)
    print(f" MINI-COURIER PLANNER | dataset={name} | parcels={len(parcels)} "
          f"| nodes={graph.n} | van={a.capacity} kg")
    print("=" * 66)
    show_table(parcels, "INPUT PARCELS (unsorted)")

    trips, left = plan_all_trips(graph, parcels, depot, a.capacity, a.two_opt)

    for t_no, trip in enumerate(trips, 1):
        print("\n" + "#" * 66)
        print(f" TRIP {t_no}")
        print("#" * 66)
        if t_no == 1:
            show_table(trip["sorted"][:15],
                       "PHASE 2a  SORTED (merge sort: deadline asc, priority desc) -- top 15")
            n = len(trip["sorted"])
            if n <= 15:
                print("\nPHASE 2b  DP TABLE (rows=parcels, columns=capacity kg)")
                print(format_dp_table(trip["knapsack"], trip["sorted"], a.capacity))
        kn = trip["knapsack"]
        greedy = knapsack_greedy(trip["sorted"], a.capacity)
        print(f"\nPHASE 2b  KNAPSACK RESULT: value={kn['total_value']} "
              f"(greedy would give {greedy}), load={kn['total_weight']}/{a.capacity} kg")
        print("  selected:", ", ".join(p["id"] for p in trip["selected"]))

        print("\nPHASE 3   ROUTE")
        print("  stop order (graph nodes):", " -> ".join(map(str, trip["order"])))
        print("  full road path          :", " -> ".join(map(str, trip["full_path"])))
        print(f"  nearest-neighbour length: {trip['nn_km']:.2f} km"
              + (f"  | after 2-opt: {trip['route_km']:.2f} km" if a.two_opt else ""))
        print("  ETAs (h):", ", ".join(f"node {s}@{trip['etas'][s]:.2f}"
                                      for s in trip["order"][1:-1]))
        print("  late parcels:", trip["late"] if trip["late"] else "none")
        print("  runtimes (ms):", ", ".join(f"{k}={v*1000:.3f}" for k, v in trip["timings"].items()))
        if t_no <= 3:
            png = os.path.join(a.out, f"route_{name}_trip{t_no}.png")
            draw_route(coords, graph, trip, depot, png, f"{name} - trip {t_no} "
                       f"({trip['route_km']:.1f} km)")
            print("  route map saved:", png)

    print("\n" + "=" * 66)
    print(f" SUMMARY: {len(trips)} trip(s), "
          f"{sum(len(t['selected']) for t in trips)}/{len(parcels)} parcels planned, "
          f"{sum(t['route_km'] for t in trips):.2f} km total")
    if left:
        print(" Not loadable (heavier than van):", ", ".join(p["id"] for p in left))
    print("=" * 66)

    with open(os.path.join(a.out, f"result_{name}.json"), "w") as f:
        json.dump([{"trip": i + 1, "parcels": [p["id"] for p in t["selected"]],
                    "route": t["order"], "km": round(t["route_km"], 2),
                    "late": t["late"]} for i, t in enumerate(trips)], f, indent=1)


if __name__ == "__main__":
    main()
