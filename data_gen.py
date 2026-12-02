"""
data_gen.py  --  Phase 1: data design + dataset generator / loader
==================================================================
Parcel record
    id           "P001"                    unique id
    customer     int  (graph node id)      delivery point
    weight_kg    int  1..15
    priority     int  1 (low) .. 5 (express)
    deadline_hr  int  hours from start of day by which it must arrive
    value        int  knapsack value = priority*10 + urgency bonus
                      urgency bonus = round((48 - deadline_hr) / 6)
                      (higher priority and tighter deadline => more valuable
                       to load on the *current* trip)

Dataset JSON  {"depot":0, "coords":[[x,y],..], "edges":[[u,v,km],..], "parcels":[..]}
"""
import json
import random

from graph import Graph, generate_graph


def make_parcel(idx, customer, rng):
    priority = rng.randint(1, 5)
    deadline = rng.randint(2, 48)
    return {
        "id": f"P{idx:03d}",
        "customer": customer,
        "weight_kg": rng.randint(1, 15),
        "priority": priority,
        "deadline_hr": deadline,
        "value": priority * 10 + round((48 - deadline) / 6),
    }


def generate_dataset(n_parcels, n_nodes, seed=1):
    g, coords = generate_graph(n_nodes, seed=seed)
    rng = random.Random(seed + 1000)
    parcels = [make_parcel(i + 1, rng.randint(1, n_nodes - 1), rng)
               for i in range(n_parcels)]
    return g, coords, parcels


def save_dataset(path, g, coords, parcels, depot=0):
    with open(path, "w") as f:
        json.dump({"depot": depot, "coords": coords,
                   "edges": [[u, v, w] for u, v, w in g.edges()],
                   "parcels": parcels}, f, indent=1)


def load_dataset(path):
    with open(path) as f:
        d = json.load(f)
    g = Graph(len(d["coords"]))
    for u, v, w in d["edges"]:
        g.add_edge(u, v, w)
    return g, d["coords"], d["parcels"], d["depot"]


if __name__ == "__main__":
    for name, n_par, n_nodes in [("small", 12, 9), ("medium", 60, 31), ("large", 300, 101)]:
        g, c, p = generate_dataset(n_par, n_nodes, seed=7)
        save_dataset(f"data/{name}.json", g, c, p)
        print(f"data/{name}.json  parcels={n_par} nodes={n_nodes} edges={len(g.edges())}")
