"""
tsp.py  --  Phase 3 (part 2): Delivery route with Nearest-Neighbour TSP
=======================================================================
The Travelling Salesman Problem is NP-hard, so the exact answer is
impractical for many stops. Nearest-Neighbour is a fast APPROXIMATION:

    start at depot -> repeatedly drive to the closest unvisited stop
    -> finally return to the depot.

    Time O(k^2) for k stops, Space O(k).
    No constant approximation guarantee in general (can be O(log k) times
    worse than optimal on metric instances), but it is simple and usually
    within ~25 % of optimal in practice.

`dist` is the all-pairs *shortest-path* matrix between stops (built with
Dijkstra), so it already respects the real road network.
"""
from itertools import permutations


def nearest_neighbor(dist, depot, stops):
    unvisited = set(stops) - {depot}
    order, cur, total = [depot], depot, 0.0
    while unvisited:
        nxt = min(unvisited, key=lambda s: dist[cur][s])
        total += dist[cur][nxt]
        order.append(nxt); unvisited.remove(nxt); cur = nxt
    total += dist[cur][depot]                    # drive back to depot
    order.append(depot)
    return order, total


def tour_length(dist, tour):
    return sum(dist[tour[i]][tour[i + 1]] for i in range(len(tour) - 1))


def brute_force_tsp(dist, depot, stops):
    """Exact optimum, O(k!). Only for k <= 8 -- used to measure NN quality."""
    stops = [s for s in stops if s != depot]
    best, best_t = float("inf"), None
    for perm in permutations(stops):
        t = [depot, *perm, depot]
        L = tour_length(dist, t)
        if L < best:
            best, best_t = L, t
    return best_t, best


def two_opt(dist, tour):
    """OPTIONAL improvement (Phase 4 suggestion, implemented as a bonus):
    repeatedly reverse a segment of the tour whenever it shortens it."""
    best = tour[:]
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                a, b, c, d = best[i - 1], best[i], best[j], best[j + 1]
                if dist[a][c] + dist[b][d] < dist[a][b] + dist[c][d] - 1e-9:
                    best[i:j + 1] = reversed(best[i:j + 1])
                    improved = True
    return best, tour_length(dist, best)
