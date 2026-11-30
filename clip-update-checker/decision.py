"""Paired model comparison and validation-only update selection."""


def compare(result, candidate, split):
    current = next(item for item in result["candidates"] if item["id"] == "0/0")
    old, new = result["datasets"][split]
    before, after = current["predictions"][split], candidate["predictions"][split]
    labels, new_labels = old["labels"], new["labels"]
    old_correct = [guess == truth for guess, truth in zip(before["0"], labels, strict=True)]
    updated_correct = [guess == truth for guess, truth in zip(after["0"], labels, strict=True)]
    flips = [i for i, (was, now) in enumerate(zip(old_correct, updated_correct, strict=True))
             if was and not now]
    n_old_correct = sum(old_correct)
    new_correct = sum(guess == truth for guess, truth in zip(after["1"], new_labels, strict=True))
    new_current = sum(guess == truth for guess, truth in zip(before["1"], new_labels, strict=True))
    return {
        "id": candidate["id"], "kind": candidate["kind"],
        "old_accuracy": 100 * sum(updated_correct) / len(labels),
        "old_drop": 100 * (n_old_correct - sum(updated_correct)) / len(labels),
        "new_accuracy": 100 * new_correct / len(new_labels),
        "new_gain": 100 * (new_correct - new_current) / len(new_labels),
        "flips": flips, "old_correct_before": n_old_correct,
        "flip_rate": 100 * len(flips) / n_old_correct if n_old_correct else None,
    }


def meets_limits(row, max_drop, min_gain, max_flips):
    return (row["old_drop"] <= max_drop and row["new_gain"] >= min_gain
            and row["flip_rate"] is not None and row["flip_rate"] <= max_flips)


def select(rows, ids, limits):
    eligible = [row for row in rows if row["id"] != "0/0" and row["id"] in ids
                and meets_limits(row, *limits)]
    return max(eligible, key=lambda row: (row["new_accuracy"], -row["flip_rate"], -row["old_drop"]),
               default=None)
