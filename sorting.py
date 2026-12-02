"""
sorting.py  --  Phase 2 (part 1): Parcel prioritisation
=======================================================
Three comparison sorts are implemented from scratch so their runtimes can be
compared in Phase 4:

    insertion_sort : O(n^2) worst/avg, O(n) best, stable, in place
    quick_sort     : O(n log n) avg, O(n^2) worst, NOT stable
    merge_sort     : O(n log n) always, stable, O(n) extra space   <-- CHOSEN

Why merge sort is the "best" choice for parcels
  * guaranteed O(n log n) -> predictable runtime for any dataset;
  * STABLE -> parcels with equal (deadline, priority) keep their arrival order;
  * parcels often arrive in partially ordered batches; merge sort does not
    degrade on them (quick sort with a bad pivot can).

Sorting key used by the planner:  (deadline_hr ascending, priority descending)
i.e. the most urgent parcel first; ties broken by higher priority.
"""


def parcel_key(p):
    """Earliest deadline first; if equal, higher priority first."""
    return (p["deadline_hr"], -p["priority"])


def insertion_sort(items, key=parcel_key):
    a = list(items)
    for i in range(1, len(a)):
        cur, k = a[i], key(a[i])
        j = i - 1
        while j >= 0 and key(a[j]) > k:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = cur
    return a


def merge_sort(items, key=parcel_key):
    a = list(items)
    if len(a) <= 1:
        return a
    mid = len(a) // 2
    left, right = merge_sort(a[:mid], key), merge_sort(a[mid:], key)
    # merge step -- '<=' keeps equal keys in original order (stability)
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    out.extend(left[i:]); out.extend(right[j:])
    return out


def quick_sort(items, key=parcel_key):
    a = list(items)
    if len(a) <= 1:
        return a
    pivot = key(a[len(a) // 2])              # middle element as pivot
    less = [x for x in a if key(x) < pivot]
    equal = [x for x in a if key(x) == pivot]
    more = [x for x in a if key(x) > pivot]
    return quick_sort(less, key) + equal + quick_sort(more, key)


def is_sorted(items, key=parcel_key):
    return all(key(items[i]) <= key(items[i + 1]) for i in range(len(items) - 1))
