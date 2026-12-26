#!/usr/bin/env python3
"""Nonogram solver: column bitsets + unit propagation + branching.

Each column tracks a bitset of placements still consistent with the
rows fixed so far; a row is feasible only where every column keeps a
placement with the needed bit. Rows whose feasible set shrinks to one
placement are applied before branching; columns with at most three
alive placements are branched on when they beat the best row.
Placements are cached per clue. Standard library only; one puzzle per
input file."""

import os
import sys

sys.setrecursionlimit(10000)


def enumerate_masks(clue, width):
    """All bitmasks (bit i set = filled) of length `width` whose filled
    runs match `clue` exactly. Clue [0] means an empty line."""
    if clue == [0]:
        return [0]
    masks = []
    n = len(clue)
    suffix_min = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_min[i] = suffix_min[i + 1] + clue[i] + (1 if i + 1 < n else 0)

    def walk(i, pos, mask):
        if i == n:
            masks.append(mask)
            return
        for start in range(pos, width - suffix_min[i] + 1):
            walk(i + 1, start + clue[i] + 1,
                 mask | (((1 << clue[i]) - 1) << start))

    walk(0, 0, 0)
    return masks


def solve(rows_clues, cols_clues, R, C):
    mask_cache = {}

    def masks_for(clue, width):
        key = (tuple(clue), width)
        if key not in mask_cache:
            mask_cache[key] = enumerate_masks(clue, width)
        return mask_cache[key]

    row_masks = [masks_for(clue, C) for clue in rows_clues]
    col_masks = [masks_for(clue, R) for clue in cols_clues]
    # col_has_one[c][r]: bitset over column placements with bit r set;
    # col_has_zero[c][r]: bitset over column placements with bit r clear.
    col_has_one, col_has_zero = [], []
    for c in range(C):
        ones = [0] * R
        zeros = [0] * R
        for i, p in enumerate(col_masks[c]):
            for r in range(R):
                if p >> r & 1:
                    ones[r] |= 1 << i
                else:
                    zeros[r] |= 1 << i
        col_has_one.append(ones)
        col_has_zero.append(zeros)
    try_order = sorted(range(R), key=lambda r: len(row_masks[r]))
    feasibility_cache = {}
    all_fixed = (1 << R) - 1

    def feasible(r, must_fill, must_clear):
        key = (r, must_fill, must_clear)
        feas = feasibility_cache.get(key)
        if feas is None:
            feas = [m for m in row_masks[r]
                    if m & must_fill == must_fill and not (m & must_clear)]
            feasibility_cache[key] = feas
        return feas

    def forced_cells(fixed_mask, col_state):
        fill_forced = [0] * R
        clear_forced = [0] * R
        pending = []
        remaining = (~fixed_mask) & all_fixed
        while remaining:
            low = remaining & -remaining
            pending.append(low.bit_length() - 1)
            remaining ^= low
        for c in range(C):
            st = col_state[c]
            ones_c, zeros_c = col_has_one[c], col_has_zero[c]
            bit = 1 << c
            for r in pending:
                if st & ones_c[r] and not (st & zeros_c[r]):
                    fill_forced[r] |= bit
                elif st & zeros_c[r] and not (st & ones_c[r]):
                    clear_forced[r] |= bit
        return fill_forced, clear_forced

    def narrow_state(r, m, col_state):
        new_state = []
        for c in range(C):
            ns = col_state[c] & (col_has_one[c][r] if m >> c & 1
                                 else col_has_zero[c][r])
            if not ns:
                return None
            new_state.append(ns)
        return new_state

    def search(fixed_mask, col_state, chosen):
        if fixed_mask == all_fixed:
            return chosen
        # Unit propagation: apply every row whose feasible set has
        # shrunk to a single placement, repeatedly, before branching.
        while True:
            fill_forced, clear_forced = forced_cells(fixed_mask, col_state)
            forced_rows = []
            for r in try_order:
                if fixed_mask >> r & 1:
                    continue
                feas = feasible(r, fill_forced[r], clear_forced[r])
                if len(feas) == 1:
                    forced_rows.append((r, feas[0]))
                elif not feas:
                    return None
            # Row-forced bits: cells all surviving placements of a
            # row agree on restrict the column bitsets too.
            row_forced = False
            for r in try_order:
                if fixed_mask >> r & 1:
                    continue
                feas = feasible(r, fill_forced[r], clear_forced[r])
                if len(feas) <= 1:
                    continue
                and_m, or_m = feas[0], feas[0]
                for m in feas[1:]:
                    and_m &= m
                    or_m |= m
                for c in range(C):
                    if (fill_forced[r] >> c) & 1 or (clear_forced[r] >> c) & 1:
                        continue
                    if (and_m >> c) & 1:
                        ns = col_state[c] & col_has_one[c][r]
                    elif not (or_m >> c) & 1:
                        ns = col_state[c] & col_has_zero[c][r]
                    else:
                        continue
                    if not ns:
                        return None
                    if ns != col_state[c]:
                        col_state[c] = ns
                        row_forced = True
            if not forced_rows and not row_forced:
                break
            for r, m in forced_rows:
                if fixed_mask >> r & 1:
                    continue
                new_state = narrow_state(r, m, col_state)
                if new_state is None:
                    return None
                col_state = new_state
                fixed_mask |= 1 << r
                chosen[r] = m
            if fixed_mask == all_fixed:
                return chosen
        # Undecided row with fewest feasible placements.
        best_r, best_pats = -1, None  # branch candidate, refined below
        for r in try_order:
            if fixed_mask >> r & 1:
                continue
            feas = feasible(r, fill_forced[r], clear_forced[r])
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
            cnt = col_state[c].bit_count()
            if cnt <= 1 or cnt > 3 or cnt >= len(best_pats):
                continue
            if best_cidx is None or cnt < len(best_cidx):
                best_c, best_cidx = c, [i for i in range(len(col_masks[c]))
                                        if col_state[c] >> i & 1]
        if best_c >= 0:
            for i in best_cidx:
                new_state = col_state[:]
                new_state[best_c] = 1 << i
                out = search(fixed_mask, new_state, chosen)
                if out is not None:
                    return out
            return None
        # Try placements that shrink the column states most first.
        scored = []
        for m in best_pats:
            new_state = narrow_state(best_r, m, col_state)
            if new_state is not None:
                scored.append((sum(x.bit_count() for x in new_state),
                               m, new_state))
        scored.sort(key=lambda t: t[0])
        for _, m, new_state in scored:
            chosen[best_r] = m
            out = search(fixed_mask | (1 << best_r), new_state, chosen)
            if out is not None:
                return out
        return None

    initial_state = [(1 << len(col_masks[c])) - 1 for c in range(C)]
    sol = search(0, initial_state, [-1] * R)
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
