#!/usr/bin/env python3
"""Nonogram solver: dynamic row-order backtracking with unit propagation.

Each column keeps a bitset of its placements still consistent with the
rows decided so far; a row is feasible only where every column still
has a placement with the needed bit. Before branching, rows whose
feasible set has shrunk to a single placement are applied directly.
Placements are cached per clue. Standard library only; one puzzle per
input file."""

import os
import sys

sys.setrecursionlimit(10000)


def all_placements(clue, width):
    """All bitmasks (bit i set = filled) of length `width` whose filled
    runs match `clue` exactly. Clue [0] means an empty line."""
    if clue == [0]:
        return [0]
    pats = []
    n = len(clue)
    suffix_min = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_min[i] = suffix_min[i + 1] + clue[i] + (1 if i + 1 < n else 0)

    def rec(i, pos, mask):
        if i == n:
            pats.append(mask)
            return
        for start in range(pos, width - suffix_min[i] + 1):
            rec(i + 1, start + clue[i] + 1,
                mask | (((1 << clue[i]) - 1) << start))

    rec(0, 0, 0)
    return pats


def solve(rows_clues, cols_clues, R, C):
    placement_cache = {}

    def cached_placements(clue, width):
        key = (tuple(clue), width)
        if key not in placement_cache:
            placement_cache[key] = all_placements(clue, width)
        return placement_cache[key]

    row_pats = [cached_placements(clue, C) for clue in rows_clues]
    col_pats = [cached_placements(clue, R) for clue in cols_clues]
    # col_ones[c][r]: bitset over column placements with bit r set;
    # col_zeros[c][r]: bitset over column placements with bit r clear.
    col_ones, col_zeros = [], []
    for c in range(C):
        ones = [0] * R
        zeros = [0] * R
        for i, p in enumerate(col_pats[c]):
            for r in range(R):
                if p >> r & 1:
                    ones[r] |= 1 << i
                else:
                    zeros[r] |= 1 << i
        col_ones.append(ones)
        col_zeros.append(zeros)
    row_order = sorted(range(R), key=lambda r: len(row_pats[r]))
    feas_cache = {}
    full_done = (1 << R) - 1

    def feasible(r, fo, fz):
        key = (r, fo, fz)
        feas = feas_cache.get(key)
        if feas is None:
            feas = [m for m in row_pats[r] if m & fo == fo and not (m & fz)]
            feas_cache[key] = feas
        return feas

    def forced_bits(done_mask, state):
        forced_ones = [0] * R
        forced_zero = [0] * R
        undecided = []
        remaining = (~done_mask) & full_done
        while remaining:
            low = remaining & -remaining
            undecided.append(low.bit_length() - 1)
            remaining ^= low
        for c in range(C):
            st = state[c]
            ones_c, zeros_c = col_ones[c], col_zeros[c]
            bit = 1 << c
            for r in undecided:
                if st & ones_c[r] and not (st & zeros_c[r]):
                    forced_ones[r] |= bit
                elif st & zeros_c[r] and not (st & ones_c[r]):
                    forced_zero[r] |= bit
        return forced_ones, forced_zero

    def apply_mask(r, m, state):
        new_state = []
        for c in range(C):
            ns = state[c] & (col_ones[c][r] if m >> c & 1
                             else col_zeros[c][r])
            if not ns:
                return None
            new_state.append(ns)
        return new_state

    def search(done_mask, state, chosen):
        if done_mask == full_done:
            return chosen
        # Unit propagation: apply every row whose feasible set has
        # shrunk to a single placement, repeatedly, before branching.
        while True:
            forced_ones, forced_zero = forced_bits(done_mask, state)
            forced_rows = []
            for r in row_order:
                if done_mask >> r & 1:
                    continue
                feas = feasible(r, forced_ones[r], forced_zero[r])
                if len(feas) == 1:
                    forced_rows.append((r, feas[0]))
                elif not feas:
                    return None
            # Row-forced bits: cells all surviving placements of a
            # row agree on restrict the column bitsets too.
            row_forced = False
            for r in row_order:
                if done_mask >> r & 1:
                    continue
                feas = feasible(r, forced_ones[r], forced_zero[r])
                if len(feas) <= 1:
                    continue
                and_m, or_m = feas[0], feas[0]
                for m in feas[1:]:
                    and_m &= m
                    or_m |= m
                for c in range(C):
                    if (forced_ones[r] >> c) & 1 or (forced_zero[r] >> c) & 1:
                        continue
                    if (and_m >> c) & 1:
                        ns = state[c] & col_ones[c][r]
                    elif not (or_m >> c) & 1:
                        ns = state[c] & col_zeros[c][r]
                    else:
                        continue
                    if not ns:
                        return None
                    if ns != state[c]:
                        state[c] = ns
                        row_forced = True
            if not forced_rows and not row_forced:
                break
            for r, m in forced_rows:
                if done_mask >> r & 1:
                    continue
                new_state = apply_mask(r, m, state)
                if new_state is None:
                    return None
                state = new_state
                done_mask |= 1 << r
                chosen[r] = m
            if done_mask == full_done:
                return chosen
        # Undecided row with fewest feasible placements.
        best_r, best_pats = -1, None
        for r in row_order:
            if done_mask >> r & 1:
                continue
            feas = feasible(r, forced_ones[r], forced_zero[r])
            if best_pats is None or len(feas) < len(best_pats):
                best_r, best_pats = r, feas
                if len(feas) <= 2:
                    break
        if not best_pats:
            return None
        # Branch on a column only when it is nearly forced (<=3
        # alive placements) and clearly fewer than the best row.
        best_c, best_cidx = -1, None
        for c in range(C):
            cnt = state[c].bit_count()
            if cnt <= 1 or cnt > 3 or cnt >= len(best_pats):
                continue
            if best_cidx is None or cnt < len(best_cidx):
                best_c, best_cidx = c, [i for i in range(len(col_pats[c]))
                                        if state[c] >> i & 1]
        if best_c >= 0:
            for i in best_cidx:
                new_state = state[:]
                new_state[best_c] = 1 << i
                out = search(done_mask, new_state, chosen)
                if out is not None:
                    return out
            return None
        # Try placements that shrink the column states most first.
        scored = []
        for m in best_pats:
            new_state = apply_mask(best_r, m, state)
            if new_state is not None:
                scored.append((sum(x.bit_count() for x in new_state),
                               m, new_state))
        scored.sort(key=lambda t: t[0])
        for _, m, new_state in scored:
            chosen[best_r] = m
            out = search(done_mask | (1 << best_r), new_state, chosen)
            if out is not None:
                return out
        return None

    init_state = [(1 << len(col_pats[c])) - 1 for c in range(C)]
    sol = search(0, init_state, [-1] * R)
    if sol is None:
        return None
    return ["".join("#" if sol[r] >> c & 1 else "." for c in range(C))
            for r in range(R)]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if not name.endswith(".in"):
                continue
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                lines = [ln.strip() for ln in fh if ln.strip()]
            R, C = map(int, lines[0].split())
            clues = [[int(x) for x in ln.split()]
                     for ln in lines[1:1 + R + C]]
            rows_clues, cols_clues = clues[:R], clues[R:]
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, name[:-3] + ".out"),
                      "w", encoding="utf-8") as fh:
                fh.write("\n".join(solve(rows_clues, cols_clues, R, C))
                         + "\n")
        return
    lines = [ln.strip() for ln in sys.stdin if ln.strip()]
    R, C = map(int, lines[0].split())
    clues = [[int(x) for x in ln.split()] for ln in lines[1:1 + R + C]]
    sys.stdout.write("\n".join(solve(clues[:R], clues[R:], R, C)) + "\n")


if __name__ == "__main__":
    main()
