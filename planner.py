"""
planner.py  --  integrates all phases into one pipeline
=======================================================
For every delivery trip:
  1. merge-sort the remaining parcels (earliest deadline, then priority)
  2. 0/1 knapsack DP picks the best set that fits the van
  3. Dijkstra from the depot + each stop -> shortest-path distance matrix
  4. nearest-neighbour TSP orders the stops; paths are expanded node by node
"""
import time

from sorting import merge_sort
from knapsack import knapsack_dp
from tsp import nearest_neighbor, two_opt

SPEED_KMH = 30.0          # average van speed used for ETA
SERVICE_HR = 0.1          # time spent at each customer


def build_distance_matrix(graph, nodes):
    """Run Dijkstra once from every stop; keep distances + predecessor maps."""
    dist, prevs = {}, {}
    for s in nodes:
        d, p = graph.dijkstra(s)
        dist[s] = {t: d[t] for t in nodes}
        prevs[s] = p
    return dist, prevs


def expand_route(graph, prevs, order):
    """Turn a stop order into the full node-by-node road path."""
    full = [order[0]]
    for a, b in zip(order, order[1:]):
        seg = graph.path_from(prevs[a], a, b)
        full.extend(seg[1:])
    return full


def plan_trip(graph, parcels, depot, capacity, start_hr=0.0, use_two_opt=False):
    timings = {}

    t = time.perf_counter()
    ordered = merge_sort(parcels)
    timings["sort"] = time.perf_counter() - t

    t = time.perf_counter()
    kn = knapsack_dp(ordered, capacity)
    timings["knapsack"] = time.perf_counter() - t
    chosen = kn["selected"]
    if not chosen:
        return None

    stops = sorted({p["customer"] for p in chosen} - {depot})
    t = time.perf_counter()
    dist, prevs = build_distance_matrix(graph, [depot] + stops)
    timings["dijkstra"] = time.perf_counter() - t

    t = time.perf_counter()
    order, length = nearest_neighbor(dist, depot, stops)
    nn_length = length
    if use_two_opt:
        order, length = two_opt(dist, order)
    timings["tsp"] = time.perf_counter() - t

    full_path = expand_route(graph, prevs, order)

    # ETA / deadline check
    clock, etas, late = start_hr, {}, []
    for a, b in zip(order, order[1:]):
        clock += dist[a][b] / SPEED_KMH
        if b != depot:
            etas[b] = clock
            clock += SERVICE_HR
    for p in chosen:
        if etas[p["customer"]] > p["deadline_hr"]:
            late.append(p["id"])

    return {
        "sorted": ordered, "knapsack": kn, "selected": chosen, "stops": stops,
        "dist": dist, "order": order, "route_km": length, "nn_km": nn_length,
        "full_path": full_path, "etas": etas, "late": late,
        "end_hr": clock, "timings": timings,
    }


def plan_all_trips(graph, parcels, depot, capacity, use_two_opt=False, max_trips=100):
    remaining, trips, clock = list(parcels), [], 0.0
    while remaining and len(trips) < max_trips:
        # parcels heavier than the van can never be loaded -> report & drop
        loadable = [p for p in remaining if p["weight_kg"] <= capacity]
        if not loadable:
            break
        trip = plan_trip(graph, loadable, depot, capacity, clock, use_two_opt)
        if trip is None:
            break
        done = {p["id"] for p in trip["selected"]}
        remaining = [p for p in remaining if p["id"] not in done]
        clock = trip["end_hr"]
        trips.append(trip)
    return trips, remaining
