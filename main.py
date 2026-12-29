#!/usr/bin/env python3
"""Nonogram solver: bitset line states, forced-cell propagation, MRV search.

Each row or column keeps a bitset of placements still consistent with
every forced cell. A work queue propagates newly forced cells between
perpendicular lines. Branching picks the undecided line with the fewest
feasible placements and tries the most constraining placements first.
Standard library only.
"""

import os
import sys

sys.setrecursionlimit(10000)

placement_store = {}
index_store = {}


def enumerate_masks(clue, width):
    """All masks of the given width satisfying a clue list."""
    if clue == [0]:
        return [0]
    found = []
    runs = len(clue)
    tail = [0] * (runs + 1)
    for i in range(runs - 1, -1, -1):
        tail[i] = tail[i + 1] + clue[i] + (1 if i + 1 < runs else 0)

    # Iterative descent: explicit stack of (run, next_start, mask).
    stack = [(0, 0, 0)]
    while stack:
        run, pos, mask = stack.pop()
        if run == runs:
            found.append(mask)
            continue
        clue_r = clue[run]
        run_mask = (1 << clue_r) - 1
        for start in range(width - tail[run], pos - 1, -1):
            stack.append((run + 1, start + clue_r + 1, mask | (run_mask << start)))
    return found


_BYTE_SET = [tuple(j for j in range(8) if b >> j & 1) for b in range(256)]


def build_index(masks, limit):
    """has_one[c]: placements with bit c set; has_zero[c]: bit c clear."""
    try:
        import numpy as _np
    except Exception:
        _np = None
    if _np is not None and len(masks) > 256:
        arr = _np.array(masks, dtype=_np.uint64)
        has_one = []
        for c in range(limit):
            packed = _np.packbits((arr >> _np.uint64(c)) & _np.uint64(1), bitorder='little')
            has_one.append(int.from_bytes(packed.tobytes(), "little"))
        full = (1 << len(masks)) - 1
        return has_one, [full & ~v for v in has_one]
    has_one = [0] * limit
    nbytes = (limit + 7) // 8
    _bs = _BYTE_SET
    for i, mask in enumerate(masks):
        bit = 1 << i
        for bi, b in enumerate(mask.to_bytes(nbytes, "little")):
            if b:
                for off in _bs[b]:
                    has_one[bi * 8 + off] |= bit
    full = (1 << len(masks)) - 1
    has_zero = [full & ~v for v in has_one]
    return has_one, has_zero


def solve(rows_clues, cols_clues, height, width):
    def masks_for(clue, limit):
        key = (tuple(clue), limit)
        if key not in placement_store:
            placement_store[key] = enumerate_masks(clue, limit)
        return placement_store[key]

    row_masks = [masks_for(clue, width) for clue in rows_clues]
    col_masks = [masks_for(clue, height) for clue in cols_clues]
    if any(not m for m in row_masks + col_masks):
        return None

    def index_for(clue, limit, masks):
        key = (tuple(clue), limit)
        if key not in index_store:
            index_store[key] = build_index(masks, limit)
        return index_store[key]

    row_index = [index_for(clue, width, m)
                 for clue, m in zip(rows_clues, row_masks)]
    col_index = [index_for(clue, height, m)
                 for clue, m in zip(cols_clues, col_masks)]
    row_full = [(1 << len(m)) - 1 for m in row_masks]
    col_full = [(1 << len(m)) - 1 for m in col_masks]

    forced_cache_row = [dict() for _ in range(height)]
    forced_cache_col = [dict() for _ in range(width)]

    def forced_cells(is_row, line, state):
        cache = forced_cache_row[line] if is_row else forced_cache_col[line]
        got = cache.get(state)
        if got is not None:
            return got
        if state.bit_count() <= 8:
            # Few placements left: AND/OR over the masks directly.
            _masks = row_masks[line] if is_row else col_masks[line]
            forced_one = -1
            forced_zero = 0
            rest = state
            while rest:
                low = rest & -rest
                rest ^= low
                _m = _masks[low.bit_length() - 1]
                forced_one &= _m
                forced_zero |= _m
            cache[state] = (forced_one, ((1 << (width if is_row else height)) - 1) ^ forced_zero)
            return cache[state]
        _ho, _hz = row_index[line] if is_row else col_index[line]
        forced_one = 0
        forced_zero = 0
        span = width if is_row else height
        for cell in range(span):
            if state & _ho[cell] == 0:
                forced_zero |= 1 << cell
            elif state & _hz[cell] == 0:
                forced_one |= 1 << cell
        cache[state] = (forced_one, forced_zero)
        return forced_one, forced_zero

    def narrow_state(row_state, col_state, queue):
        applied_one = [0] * (height + width)
        applied_zero = [0] * (height + width)
        queued = bytearray(height + width)
        for is_row, line in queue:
            queued[line if is_row else height + line] = True
        head = 0
        while head < len(queue):
            is_row, line = queue[head]
            head += 1
            lid = line if is_row else height + line
            queued[lid] = False
            state = row_state[line] if is_row else col_state[line]
            if not state:
                return False
            if state & (state - 1) == 0:
                # Single feasible placement: forced cells are the mask itself.
                _mask = (row_masks[line] if is_row else col_masks[line])[state.bit_length() - 1]
                f_one = _mask
                f_zero = ((1 << (width if is_row else height)) - 1) ^ _mask
            else:
                f_one, f_zero = forced_cells(is_row, line, state)
            new_one = f_one & ~applied_one[lid]
            new_zero = f_zero & ~applied_zero[lid]
            applied_one[lid] = f_one
            applied_zero[lid] = f_zero
            if not new_one and not new_zero:
                continue
            if is_row:
                rest = new_one
                while rest:
                    low = rest & -rest
                    cell = low.bit_length() - 1
                    rest ^= low
                    nxt = col_state[cell] & col_index[cell][0][line]
                    if not nxt:
                        return False
                    if nxt != col_state[cell]:
                        col_state[cell] = nxt
                        if not queued[height + cell]:
                            queue.append((False, cell))
                            queued[height + cell] = True
                rest = new_zero
                while rest:
                    low = rest & -rest
                    cell = low.bit_length() - 1
                    rest ^= low
                    nxt = col_state[cell] & col_index[cell][1][line]
                    if not nxt:
                        return False
                    if nxt != col_state[cell]:
                        col_state[cell] = nxt
                        if not queued[height + cell]:
                            queue.append((False, cell))
                            queued[height + cell] = True
            else:
                rest = new_one
                while rest:
                    low = rest & -rest
                    row = low.bit_length() - 1
                    rest ^= low
                    nxt = row_state[row] & row_index[row][0][line]
                    if not nxt:
                        return False
                    if nxt != row_state[row]:
                        row_state[row] = nxt
                        if not queued[row]:
                            queue.append((True, row))
                            queued[row] = True
                rest = new_zero
                while rest:
                    low = rest & -rest
                    row = low.bit_length() - 1
                    rest ^= low
                    nxt = row_state[row] & row_index[row][1][line]
                    if not nxt:
                        return False
                    if nxt != row_state[row]:
                        row_state[row] = nxt
                        if not queued[row]:
                            queue.append((True, row))
                            queued[row] = True
        return True

    def search(row_state, col_state):
        # Undecided line with the fewest feasible placements.
        target = None  # (count, is_row, line)
        _bc = int.bit_count
        for row in range(height):
            count = _bc(row_state[row])
            if count > 1 and (target is None or count < target[0]):
                target = (count, True, row)
                if count == 2: break
        for col in range(width):
            if target is not None and target[0] == 2:
                break
            count = _bc(col_state[col])
            if count > 1 and (target is None or count < target[0]):
                target = (count, False, col)
        if target is None:
            return row_state, col_state
        _, is_row, line = target
        masks = row_masks[line] if is_row else col_masks[line]
        state = row_state[line] if is_row else col_state[line]
        options = []
        rest = state
        while rest:
            bit = rest & -rest
            rest ^= bit
            options.append(bit)

        for bit in options:
            rows_copy = row_state[:]
            cols_copy = col_state[:]
            if is_row:
                rows_copy[line] = bit
                work = [(True, line)]
            else:
                cols_copy[line] = bit
                work = [(False, line)]
            if narrow_state(rows_copy, cols_copy, work):
                outcome = search(rows_copy, cols_copy)
                if outcome is not None:
                    return outcome
        return None

    seed_rows = row_full[:]
    seed_cols = col_full[:]
    seed_queue = [(True, r) for r in range(height)] + \
        [(False, c) for c in range(width)]
    if not narrow_state(seed_rows, seed_cols, seed_queue):
        return None
    outcome = search(seed_rows, seed_cols)
    if outcome is None:
        return None
    final_rows, _ = outcome
    picture = []
    for row in range(height):
        state = final_rows[row]
        if state == 0 or state & (state - 1):
            return None
        mask = row_masks[row][state.bit_length() - 1]
        picture.append("".join("#" if mask >> cell & 1 else "."
                               for cell in range(width)))
    return picture


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if not name.endswith(".in"):
                continue
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                lines = [ln.strip() for ln in fh if ln.strip()]
            height, width = map(int, lines[0].split())
            clues = [[int(x) for x in ln.split()]
                     for ln in lines[1:1 + height + width]]
            rows_clues, cols_clues = clues[:height], clues[height:]
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, name[:-3] + ".out"),
                      "w", encoding="utf-8") as fh:
                fh.write("\n".join(solve(rows_clues, cols_clues,
                                          height, width)) + "\n")
        return
    lines = [ln.strip() for ln in sys.stdin if ln.strip()]
    height, width = map(int, lines[0].split())
    clues = [[int(x) for x in ln.split()] for ln in lines[1:1 + height + width]]
    sys.stdout.write("\n".join(solve(clues[:height], clues[height:],
                                     height, width)) + "\n")


if __name__ == "__main__":
    main()
