"""
graph.py  --  Phase 3 (part 1): Customer road graph + Dijkstra
==============================================================
Representation : adjacency list  {node: [(neighbour, distance_km), ...]}
                 (sparse road network -> O(V+E) memory, better than a matrix)
Node 0 is always the depot; other nodes are customer / junction locations.

Dijkstra (binary heap via heapq, lazy deletion)
    Time  : O((V + E) log V)      Space : O(V)
    Valid because every road length is non-negative.
"""
import heapq
import math
import random


class Graph:
    def __init__(self, n_nodes):
        self.n = n_nodes
        self.adj = {i: [] for i in range(n_nodes)}

    def add_edge(self, u, v, w):
        self.adj[u].append((v, w))
        self.adj[v].append((u, w))               # roads are two-way

    def edges(self):
        return [(u, v, w) for u in self.adj for v, w in self.adj[u] if u < v]

    def dijkstra(self, source):
        dist = {i: math.inf for i in self.adj}
        prev = {i: None for i in self.adj}
        dist[source] = 0.0
        heap = [(0.0, source)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:                       # stale heap entry -> skip
                continue
            for v, w in self.adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v], prev[v] = nd, u
                    heapq.heappush(heap, (nd, v))
        return dist, prev

    @staticmethod
    def path_from(prev, source, target):
        path, cur = [], target
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        return path if path and path[0] == source else []


def bellman_ford(graph, source):
    """Slow reference implementation, used only to cross-check Dijkstra in tests."""
    dist = {i: math.inf for i in graph.adj}
    dist[source] = 0.0
    for _ in range(graph.n - 1):
        changed = False
        for u in graph.adj:
            for v, w in graph.adj[u]:
                if dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w; changed = True
        if not changed:
            break
    return dist


def generate_graph(n_nodes, seed=1, k=3, size=100):
    """Random connected road network on a size x size km square."""
    rng = random.Random(seed)
    coords = [(round(rng.uniform(0, size), 1), round(rng.uniform(0, size), 1))
              for _ in range(n_nodes)]
    g = Graph(n_nodes)
    seen = set()

    def link(u, v):
        if u == v or (min(u, v), max(u, v)) in seen:
            return
        seen.add((min(u, v), max(u, v)))
        e = math.dist(coords[u], coords[v])
        g.add_edge(u, v, round(e * rng.uniform(1.0, 1.3), 2))   # roads are curvy

    # 1) connect every node to its k nearest neighbours
    for u in range(n_nodes):
        near = sorted((v for v in range(n_nodes) if v != u),
                      key=lambda v: math.dist(coords[u], coords[v]))[:k]
        for v in near:
            link(u, v)

    # 2) guarantee connectivity: join components through their closest pair
    while True:
        comp = _components(g)
        if len(comp) == 1:
            break
        base = comp[0]
        others = [x for c in comp[1:] for x in c]
        u, v = min(((a, b) for a in base for b in others),
                   key=lambda t: math.dist(coords[t[0]], coords[t[1]]))
        link(u, v)
    return g, coords


def _components(g):
    seen, comps = set(), []
    for s in g.adj:
        if s in seen:
            continue
        stack, comp = [s], []
        seen.add(s)
        while stack:
            u = stack.pop(); comp.append(u)
            for v, _ in g.adj[u]:
                if v not in seen:
                    seen.add(v); stack.append(v)
        comps.append(comp)
    return comps
