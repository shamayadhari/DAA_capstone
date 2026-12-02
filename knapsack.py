"""
knapsack.py  --  Phase 2 (part 2): Box filling with Dynamic Programming
=======================================================================
0/1 knapsack:  each parcel is either loaded on the van or left behind.

    weight  = parcel weight (integer kg)
    value   = parcel "importance" (priority + urgency bonus, see data_gen.py)
    capacity= van load limit (kg)

Recurrence (i = first i parcels, w = capacity left)
    dp[i][w] = dp[i-1][w]                                   if wt[i] > w
             = max(dp[i-1][w], dp[i-1][w-wt[i]] + val[i])   otherwise

Time  : O(n * W)      Space : O(n * W)  (full table kept so we can
                                         back-track which parcels were chosen)
Greedy (best value/weight ratio) is NOT always optimal for 0/1 knapsack,
which is why DP is used.
"""
from itertools import combinations


def knapsack_dp(parcels, capacity):
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        wt, val = parcels[i - 1]["weight_kg"], parcels[i - 1]["value"]
        for w in range(capacity + 1):
            dp[i][w] = dp[i - 1][w]
            if wt <= w and dp[i - 1][w - wt] + val > dp[i][w]:
                dp[i][w] = dp[i - 1][w - wt] + val

    # back-track through the table to recover the chosen parcels
    chosen, w = [], capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:           # parcel i was taken
            chosen.append(parcels[i - 1])
            w -= parcels[i - 1]["weight_kg"]
    chosen.reverse()
    return {
        "selected": chosen,
        "total_value": dp[n][capacity],
        "total_weight": sum(p["weight_kg"] for p in chosen),
        "table": dp,
    }


def knapsack_bruteforce(parcels, capacity):
    """O(2^n) checker used only in tests (n <= ~15)."""
    best = 0
    for r in range(len(parcels) + 1):
        for combo in combinations(parcels, r):
            if sum(p["weight_kg"] for p in combo) <= capacity:
                best = max(best, sum(p["value"] for p in combo))
    return best


def knapsack_greedy(parcels, capacity):
    """Value/weight greedy -- shown only to demonstrate it can be sub-optimal."""
    total_w = total_v = 0
    for p in sorted(parcels, key=lambda p: p["value"] / p["weight_kg"], reverse=True):
        if total_w + p["weight_kg"] <= capacity:
            total_w += p["weight_kg"]; total_v += p["value"]
    return total_v


def format_dp_table(result, parcels, capacity, max_cols=21):
    """Pretty-print (a slice of) the DP table for the report / screenshots."""
    step = max(1, capacity // (max_cols - 1))
    cols = list(range(0, capacity + 1, step))
    if cols[-1] != capacity:
        cols.append(capacity)
    head = "item\\cap " + "".join(f"{c:>5}" for c in cols)
    lines = [head, "-" * len(head)]
    for i, row in enumerate(result["table"]):
        label = "none" if i == 0 else parcels[i - 1]["id"]
        lines.append(f"{label:<9}" + "".join(f"{row[c]:>5}" for c in cols))
    return "\n".join(lines)
