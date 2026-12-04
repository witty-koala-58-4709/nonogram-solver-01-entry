# Nonogram solver

Self-written Nonogram solver for make.fun (`nonogram-solver-01-run-20261202`).

Method: exact line solving by dynamic programming (a cell is forced only if
every placement consistent with the clues and the known cells agrees on it),
iterated to a fixed point over rows and columns, then iterated probing (try
both values of every unknown cell with full propagation; a value that
contradicts forces the other), then nested backtracking search for whatever
is left. Deterministic: fixed orders and a fixed work budget counted in line
solves, never the wall clock, so two executions write identical bytes.

Practice set: **600,000 / 1,000,000** (6 of 10 puzzles solved; house
baseline line-guess 1.0.0 scores 200,000). Run time ~25 s of the 60 s wall.
