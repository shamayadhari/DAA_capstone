"""Correctness evidence (Phase 4).  Run:  python tests.py"""
import random
import unittest

from data_gen import generate_dataset, make_parcel
from graph import bellman_ford
from knapsack import knapsack_bruteforce, knapsack_dp
from planner import build_distance_matrix, plan_all_trips
from sorting import insertion_sort, is_sorted, merge_sort, parcel_key, quick_sort
from tsp import brute_force_tsp, nearest_neighbor, two_opt, tour_length


def rand_parcels(n, seed):
    rng = random.Random(seed)
    return [make_parcel(i + 1, rng.randint(1, 5), rng) for i in range(n)]


class TestSorting(unittest.TestCase):
    def test_all_sorts_agree_with_python_sorted(self):
        for seed in range(20):
            ps = rand_parcels(random.Random(seed).randint(0, 60), seed)
            ref = sorted(ps, key=parcel_key)
            for f in (insertion_sort, merge_sort):          # stable sorts -> identical order
                self.assertEqual(f(ps), ref)
            self.assertTrue(is_sorted(quick_sort(ps)))

    def test_merge_sort_is_stable(self):
        ps = [{"id": i, "priority": 3, "deadline_hr": 10} for i in range(10)]
        self.assertEqual([p["id"] for p in merge_sort(ps)], list(range(10)))


class TestKnapsack(unittest.TestCase):
    def test_dp_matches_bruteforce(self):
        for seed in range(30):
            ps = rand_parcels(10, seed)
            cap = random.Random(seed).randint(10, 60)
            r = knapsack_dp(ps, cap)
            self.assertEqual(r["total_value"], knapsack_bruteforce(ps, cap))
            self.assertLessEqual(r["total_weight"], cap)
            self.assertEqual(sum(p["value"] for p in r["selected"]), r["total_value"])


class TestGraph(unittest.TestCase):
    def test_dijkstra_matches_bellman_ford(self):
        for seed in range(5):
            g, _, _ = generate_dataset(5, 40, seed)
            d, _ = g.dijkstra(0)
            bf = bellman_ford(g, 0)
            for v in g.adj:
                self.assertAlmostEqual(d[v], bf[v], places=6)

    def test_path_length_equals_distance(self):
        g, _, _ = generate_dataset(5, 30, 3)
        d, prev = g.dijkstra(0)
        path = g.path_from(prev, 0, 17)
        w = {(u, v): c for u in g.adj for v, c in g.adj[u]}
        self.assertAlmostEqual(sum(w[(a, b)] for a, b in zip(path, path[1:])), d[17], places=6)


class TestTSP(unittest.TestCase):
    def test_nn_visits_all_and_is_close_to_optimal(self):
        ratios = []
        for seed in range(10):
            g, _, _ = generate_dataset(5, 30, seed)
            stops = [3, 7, 11, 15, 19, 23, 27]
            dist, _ = build_distance_matrix(g, [0] + stops)
            order, L = nearest_neighbor(dist, 0, stops)
            self.assertEqual(sorted(order[1:-1]), sorted(stops))
            self.assertEqual(order[0], order[-1], 0)
            _, opt = brute_force_tsp(dist, 0, stops)
            self.assertGreaterEqual(L + 1e-9, opt)
            _, L2 = two_opt(dist, order)
            self.assertLessEqual(L2, L + 1e-9)
            ratios.append(L / opt)
        print(f"\n  NN/optimal ratio over 10 graphs: avg={sum(ratios)/10:.3f} max={max(ratios):.3f}")


class TestPipeline(unittest.TestCase):
    def test_every_parcel_planned_once(self):
        g, _, ps = generate_dataset(40, 25, 5)
        trips, left = plan_all_trips(g, ps, 0, 50)
        ids = [p["id"] for t in trips for p in t["selected"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids) + len(left), 40)
        for t in trips:
            self.assertLessEqual(t["knapsack"]["total_weight"], 50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
