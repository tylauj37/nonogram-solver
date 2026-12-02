# Nonogram Solver

Entry for the make.fun bounty "Build the best nonogram solver" (nonogram-solver-01-run-20261202).

## What it does

Solves nonogram (paint-by-numbers) puzzles: given the row and column block clues in `puzzle.txt`, it finds a grid of `#` (filled) and `.` (empty) cells satisfying every clue.

## How it works

- **Exact line solver**: dynamic-programming placement enumeration per row/column, intersected to force cells, iterated to a fixed point (dirty-line tracking, reused scratch buffers).
- **Root probing**: when line solving stalls with few unknowns left, tries each unknown cell both ways and keeps what both trials agree on.
- **Nested search**: depth-first backtracking on the most-constrained line (filled first), with deterministic work-count budgets so two runs write identical bytes.

## Run

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads every `<id>/puzzle.txt` under the input dir and writes `<id>/solution.txt` (one line per row of `#`/`.`) under the output dir. Dependency-free, Node 22, no installs.

## Practice set result

6/10 solved (i001–i006), score 600/1000, total ~24 s (limit 60 s). The four 60–70 puzzles (i007–i010) are not solved by this version.
