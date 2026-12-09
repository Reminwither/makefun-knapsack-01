"""Exact 0/1 knapsack solver for the make.fun file runner."""

from bisect import bisect_right
from heapq import merge, nlargest
from math import gcd
from os import environ, scandir
from pathlib import Path


DP_LIMIT = 2_000_000


def capacity_dp(items, capacity):
    best = [0] * (capacity + 1)
    for weight, value in items:
        # Going down keeps the source entry from the previous item.
        for limit in range(capacity, weight - 1, -1):
            candidate = best[limit - weight] + value
            if candidate > best[limit]:
                best[limit] = candidate
    return best[capacity]


def value_dp(items, capacity, total_value):
    minimum = [0] + [capacity + 1] * total_value
    reached = 0
    for weight, value in items:
        for score in range(reached, -1, -1):
            candidate = minimum[score] + weight
            target = score + value
            if candidate < minimum[target]:
                minimum[target] = candidate
        reached += value

    for score in range(reached, -1, -1):
        if minimum[score] <= capacity:
            return score


def subset_sums(items, capacity):
    sums = [(0, 0)]
    for weight, value in items:
        room = capacity - weight
        sums += [(w + weight, v + value) for w, v in sums if w <= room]
    return sums


def meet_in_middle(items, capacity):
    middle = len(items) // 2
    right = subset_sums(items[:middle], capacity)
    right.sort()
    weights = [0]
    values = [0]
    for weight, value in right:
        if value > values[-1]:
            if weight == weights[-1]:
                values[-1] = value
            else:
                weights.append(weight)
                values.append(value)

    best = 0
    search = bisect_right
    for weight, value in subset_sums(items[middle:], capacity):
        candidate = value + values[search(weights, capacity - weight) - 1]
        if candidate > best:
            best = candidate
    return best


def pareto_frontier(items, capacity):
    frontier = [(0, 0)]
    for weight, value in items:
        shifted = []
        for old_weight, old_value in frontier:
            new_weight = old_weight + weight
            if new_weight > capacity:
                break
            shifted.append((new_weight, old_value + value))

        updated = []
        best = -1
        for new_weight, new_value in merge(frontier, shifted):
            if new_value > best:
                best = new_value
                if updated and updated[-1][0] == new_weight:
                    updated[-1] = (new_weight, new_value)
                else:
                    updated.append((new_weight, new_value))
        frontier = updated
    return frontier[-1][1]


def solve(groups, capacity, total_weight, total_value):
    if total_weight <= capacity:
        return total_value

    items = []
    reduced_weight = reduced_value = 0
    for weight, values in groups.items():
        limit = capacity // weight
        if len(values) > limit:
            # A subset uses at most limit items of this weight. Each
            # discarded choice can be replaced with an unused kept one.
            if limit * 4 < len(values):
                values = nlargest(limit, values)
            else:
                values = sorted(values, reverse=True)[:limit]
        items.extend((weight, value) for value in values)
        reduced_weight += weight * len(values)
        reduced_value += sum(values)

    if reduced_weight <= capacity:
        return reduced_value

    # Common factors shrink the DP axes without changing feasible subsets.
    weight_unit = gcd(*groups)
    if weight_unit > 1:
        capacity //= weight_unit
        items = [(weight // weight_unit, value) for weight, value in items]

    value_unit = gcd(*(value for _, value in items))
    if value_unit > 1:
        reduced_value //= value_unit
        items = [(weight, value // value_unit) for weight, value in items]

    count = len(items)
    weight_work = count * capacity
    value_work = count * reduced_value
    dp_work = min(weight_work, value_work)
    if count <= 30:
        half = count // 2
        # Account for tuple creation, sorting and binary searches.
        subset_work = 4 * ((1 << half) + (1 << (count - half)))
        if dp_work > DP_LIMIT or subset_work < dp_work:
            return meet_in_middle(items, capacity) * value_unit

    if dp_work <= DP_LIMIT:
        if weight_work <= value_work:
            return capacity_dp(items, capacity) * value_unit
        return value_dp(items, capacity, reduced_value) * value_unit

    return pareto_frontier(items, capacity) * value_unit


def main():
    with scandir(environ.get("MAKEFUN_INPUT_DIR", "/input")) as entries:
        input_path = Path(next(entry.path for entry in entries if entry.name.endswith(".in")))
    numbers = map(int, input_path.read_bytes().split())
    read = numbers.__next__
    answers = []
    for _ in range(read()):
        count, capacity = read(), read()
        groups = {}
        total_weight = total_value = 0
        for _ in range(count):
            weight, value = read(), read()
            if weight <= capacity and value:
                groups.setdefault(weight, []).append(value)
                total_weight += weight
                total_value += value
        answers.append(str(solve(groups, capacity, total_weight, total_value)))

    output_dir = Path(environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / input_path.with_suffix(".out").name).write_text(
        "\n".join(answers) + "\n", encoding="ascii"
    )


if __name__ == "__main__":
    main()
