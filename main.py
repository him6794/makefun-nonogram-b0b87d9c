#!/usr/bin/env python3
"""Nonogram solver v2: bidirectional bitset propagation + MRV branching.

Each row/column keeps a bitset of placements still consistent with all
forced cells. A queue propagates forced cells (cells where all surviving
placements agree) between perpendicular lines. Branching picks the
undecided line with fewest feasible placements. Standard library only.
"""

import os
import sys

sys.setrecursionlimit(10000)


_PATS_CACHE={}; _IDX_CACHE={}
def all_placements(clue, width):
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


def build_index(pats, width):
    """ones[c]: bitset over placements with bit c set; zeros[c]: bit c clear."""
    ones = [0] * width
    zeros = [0] * width
    for i, p in enumerate(pats):
        bit = 1 << i
        for c in range(width):
            if p >> c & 1:
                ones[c] |= bit
            else:
                zeros[c] |= bit
    return ones, zeros


def solve(rows_clues, cols_clues, R, C):
    def pats_for(clue, width):
        key = (tuple(clue), width)
        if key not in _PATS_CACHE:
            _PATS_CACHE[key] = all_placements(clue, width)
        return _PATS_CACHE[key]

    row_pats = [pats_for(clue, C) for clue in rows_clues]
    col_pats = [pats_for(clue, R) for clue in cols_clues]
    if any(not p for p in row_pats + col_pats):
        return None
    def idx_for(clue, width, pats):
        key = (tuple(clue), width)
        if key not in _IDX_CACHE:
            _IDX_CACHE[key] = build_index(pats, width)
        return _IDX_CACHE[key]
    row_idx = [idx_for(clue, C, p) for clue, p in zip(rows_clues, row_pats)]
    col_idx = [idx_for(clue, R, p) for clue, p in zip(cols_clues, col_pats)]
    row_full = [(1 << len(p)) - 1 for p in row_pats]
    col_full = [(1 << len(p)) - 1 for p in col_pats]

    forced_cache = {}

    def forced_masks(is_row, idx, S):
        key = (is_row, idx, S)
        got = forced_cache.get(key)
        if got is not None:
            return got
        ones, zeros = row_idx[idx] if is_row else col_idx[idx]
        f1 = 0
        f0 = 0
        width = C if is_row else R
        for c in range(width):
            if S & ones[c] == 0:
                f0 |= 1 << c
            elif S & zeros[c] == 0:
                f1 |= 1 << c
        forced_cache[key] = (f1, f0)
        return f1, f0

    def propagate(row_state, col_state, queue):
        applied1 = [0] * (R + C)
        applied0 = [0] * (R + C)
        in_q = [False] * (R + C)
        for is_row, idx in queue:
            in_q[idx if is_row else R + idx] = True
        head = 0
        while head < len(queue):
            is_row, idx = queue[head]
            head += 1
            lid = idx if is_row else R + idx
            in_q[lid] = False
            S = row_state[idx] if is_row else col_state[idx]
            if not S:
                return False
            f1, f0 = forced_masks(is_row, idx, S)
            d1 = f1 & ~applied1[lid]
            d0 = f0 & ~applied0[lid]
            applied1[lid] = f1
            applied0[lid] = f0
            if not d1 and not d0:
                continue
            if is_row:
                for c in range(C):
                    if (d1 >> c) & 1:
                        ns = col_state[c] & col_idx[c][0][idx]
                    elif (d0 >> c) & 1:
                        ns = col_state[c] & col_idx[c][1][idx]
                    else:
                        continue
                    if not ns:
                        return False
                    if ns != col_state[c]:
                        col_state[c] = ns
                        if not in_q[R + c]:
                            queue.append((False, c))
                            in_q[R + c] = True
            else:
                for r in range(R):
                    if (d1 >> r) & 1:
                        ns = row_state[r] & row_idx[r][0][idx]
                    elif (d0 >> r) & 1:
                        ns = row_state[r] & row_idx[r][1][idx]
                    else:
                        continue
                    if not ns:
                        return False
                    if ns != row_state[r]:
                        row_state[r] = ns
                        if not in_q[r]:
                            queue.append((True, r))
                            in_q[r] = True
        return True

    def search(row_state, col_state):
        # pick undecided line with fewest feasible placements
        best = None  # (count, is_row, idx)
        for r in range(R):
            cnt = row_state[r].bit_count()
            if cnt > 1 and (best is None or cnt < best[0]):
                best = (cnt, True, r)
        for c in range(C):
            cnt = col_state[c].bit_count()
            if cnt > 1 and (best is None or cnt < best[0]):
                best = (cnt, False, c)
        if best is None:
            return row_state, col_state
        _, is_row, idx = best
        pats = row_pats[idx] if is_row else col_pats[idx]
        S = row_state[idx] if is_row else col_state[idx]
        # try placements, most-constraining first (largest runs first is
        # arbitrary; use placement order)
        cands = []
        m = S
        while m:
            bit = m & -m
            m ^= bit
            cands.append(bit)
        # most-constraining first: placements that leave the fewest
        # perpendicular placements survive tend to fail/propagate sooner
        def score(bit):
            p = pats[bit.bit_length() - 1]
            if is_row:
                tot = 0
                for c in range(C):
                    tot += (col_state[c] & (col_idx[c][0][idx] if p >> c & 1 else col_idx[c][1][idx])).bit_count()
            else:
                tot = 0
                for r in range(R):
                    tot += (row_state[r] & (row_idx[r][0][idx] if p >> r & 1 else row_idx[r][1][idx])).bit_count()
            return tot
        cands.sort(key=score)
        for bit in cands:
            rs = row_state[:]
            cs = col_state[:]
            if is_row:
                rs[idx] = bit
                q = [(True, idx)]
            else:
                cs[idx] = bit
                q = [(False, idx)]
            if propagate(rs, cs, q):
                out = search(rs, cs)
                if out is not None:
                    return out
        return None

    rs0 = row_full[:]
    cs0 = col_full[:]
    init_q = [(True, r) for r in range(R)] + [(False, c) for c in range(C)]
    if not propagate(rs0, cs0, init_q):
        return None
    out = search(rs0, cs0)
    if out is None:
        return None
    rs, _ = out
    sol = []
    for r in range(R):
        S = rs[r]
        # single placement remains
        if S == 0 or S & (S - 1):
            return None
        p = row_pats[r][S.bit_length() - 1]
        sol.append("".join("#" if p >> c & 1 else "." for c in range(C)))
    return sol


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
