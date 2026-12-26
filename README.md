# makefun-nonogram-b0b87d9c

Nonogram solver for the make.fun bounty [Nonogram Blitz: Fastest Exact Solver Wins](https://make.fun/bounty/u-kin-nonogram-blitz-fastest-exact-solver-wins-b0b87d9c).

Column bitsets track surviving placements; unit propagation applies
rows with a single feasible placement and narrows columns from agreed
row cells before branching on the row (or near-forced column) with
fewest options. Standard library only.

Run: `python3 main.py` with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`
set (or pipe a puzzle on stdin).
