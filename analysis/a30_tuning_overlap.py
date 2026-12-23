"""
How many Test firms were in the data used to choose the hyperparameter settings
(Section 3.7 and Appendix C).

The settings in Table 3 go back to a search on all 5,314 respondents (notebook
cell 21: a 60/20/20 stratified split with seed 42, and the label with the
self-assessment item scaled as v / 5). The analytic sample in the paper has 4,768
firms and its own split. This script re-creates both splits, checks them against
the saved Test labels, and counts the overlap.

It re-implements scikit-learn's StratifiedShuffleSplit and numpy's legacy
generator, so it needs only the Python standard library.
Usage: python3 analysis/a30_tuning_overlap.py
"""
import csv
import math
import random

from a29_one_factor_omega import HERE, RAW, read_rows, sub_scores

SEED = 42


class LegacyRandom:
    """numpy.random.RandomState(seed), limited to permutation()."""

    def __init__(self, seed):
        key, x = [], seed & 0xFFFFFFFF
        for pos in range(624):
            key.append(x)
            x = (1812433253 * (x ^ (x >> 30)) + pos + 1) & 0xFFFFFFFF
        self.r = random.Random()
        self.r.setstate((3, tuple(key) + (624,), None))

    def permutation(self, x):
        a = list(range(x)) if isinstance(x, int) else list(x)
        for i in range(len(a) - 1, 0, -1):
            mask = (1 << i.bit_length()) - 1
            j = self.r.getrandbits(32) & mask
            while j > i:
                j = self.r.getrandbits(32) & mask
            a[i], a[j] = a[j], a[i]
        return a


def class_quota(counts, n, rng):
    exact = [c / sum(counts) * n for c in counts]
    take = [math.floor(x) for x in exact]
    need, left = n - sum(take), [x - t for x, t in zip(exact, take)]
    for v in sorted(set(left), reverse=True):
        if need == 0:
            break
        tied = [i for i, q in enumerate(left) if q == v]
        add = min(len(tied), need)
        for k in rng.permutation(len(tied))[:add]:
            take[tied[k]] += 1
        need -= add
    return take


def stratified_split(ids, label, test_size):
    n = len(ids)
    n_test = math.ceil(test_size * n)
    rng = LegacyRandom(SEED)
    groups = [[i for i in ids if label[i] == k] for k in (0, 1)]
    counts = [len(g) for g in groups]
    n_tr = class_quota(counts, n - n_test, rng)
    n_te = class_quota([c - t for c, t in zip(counts, n_tr)], n_test, rng)
    train, test = [], []
    for g, a, b in zip(groups, n_tr, n_te):
        order = [g[i] for i in rng.permutation(len(g))]
        train += order[:a]
        test += order[a:a + b]
    return rng.permutation(train), rng.permutation(test)


def median_label(score):
    s = sorted(score.values())
    n = len(s)
    m = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    return {i: int(v >= m) for i, v in score.items()}


def saved_labels(folder):
    with open(HERE / folder / "m5_test_probabilities.csv") as f:
        return [int(float(r["y_test"])) for r in csv.DictReader(f)]


def main():
    assert LegacyRandom(42).permutation(10) == [8, 1, 5, 0, 7, 2, 9, 4, 3, 6]
    rows = sub_scores(read_rows(RAW))
    everyone = {i: r[0] + r[1] + r[2] + (r[3] * 4 + 1) / 5 for i, (r, _) in enumerate(rows)}
    present = {i: r[0] + r[1] + r[2] + r[3] for i, (r, blank) in enumerate(rows) if not blank}
    old, new = median_label(everyone), median_label(present)
    old_fit, old_test = stratified_split(list(old), old, 0.20)
    old_train, old_val = stratified_split(old_fit, old, 0.25)
    new_fit, new_test = stratified_split(list(new), new, 0.20)
    new_train, new_val = stratified_split(new_fit, new, 0.25)
    assert [old[i] for i in old_test] == saved_labels("results_notebook"), "earlier split not reproduced"
    assert [new[i] for i in new_test] == saved_labels("results_primary"), "present split not reproduced"
    used = set(old_train) | set(old_val)
    k = sum(i in used for i in new_test)
    lines = [f"Earlier split (all respondents): {len(old_train):,} / {len(old_val):,} / {len(old_test):,}",
             f"Present split (analytic sample): {len(new_train):,} / {len(new_val):,} / {len(new_test):,}",
             "Both Test label sequences match the saved m5_test_probabilities.csv files.",
             f"Present Test firms in the earlier Training or Validation data: {k} of {len(new_test)} ({k / len(new_test):.0%})"]
    (HERE / "results_primary" / "a30_tuning_overlap.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
