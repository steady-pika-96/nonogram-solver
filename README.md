# Nonogram solver

An exact nonogram (paint-by-numbers) solver written for make.fun's
"Build the best nonogram solver, 2 December 2026" bounty. Entry point is
`main.ts` at the repository root (Node 22, no dependencies): it reads every
instance under `MAKEFUN_INPUT_DIR` (default `/input`) and writes
`MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (default `/output`) for each.

## How it works

- **Line automata.** Every row/column clue is compiled into a template
  automaton. A line's reachable-state set is carried as a BigInt bitset, so
  a forward/backward reachability pass over a line costs a handful of
  bigint operations per cell and yields, for every cell, whether some valid
  completion of the line fills it and whether some leaves it empty — exactly
  the intersection of all valid line patterns, computed by DP instead of
  enumerating patterns (a random ~50%-density line 70 cells wide has more
  patterns than could ever be listed). Forced cells propagate across rows
  and columns to a fixed point.
- **Probing.** Line propagation alone settles almost nothing on random
  puzzles, so the workhorse for small and medium instances is probing:
  tentatively set an unknown cell, propagate, and rule out a value that
  contradicts; cells both trials agree on are set as well. Probing runs to
  a fixed point, and a depth-first search (branching on an unknown cell of
  the line with the fewest unknowns) probes at every node.
- **Count-guided search.** For the large tier (60–70 a side), where a full
  probing sweep forces almost nothing, the solver counts each line's
  arrangements with a deterministic-automaton DP and branches on the cell
  whose filled/empty arrangement shares (row × column) are most useful,
  trying the more likely value first.
- **Time management.** The whole set shares one 60-second wall. Small
  instances are solved first under deterministic work budgets; large ones
  then share the remaining wall in equal slices, with a second pass
  redistributing leftovers, and a global brake at 48 s. A format-valid
  fallback grid is written for every instance before solving starts, so no
  instance is ever left unanswered.

## Practice results

On the kit's practice set the solver answers 6 of 10 instances correctly
(score 600,000 of 1,000,000; the house baseline `line-guess 1.0.0` scores
200,000): all instances up to 49×40 are solved, in ~1.3 s of the wall in
total. The four 60–70 instances are the known hard core — they resist this
solver (and the kit's own reference search) within the wall.

## License

MIT (see `LICENSE`).
