# Pass lines

One file for each gate whose pass line is registered (FR-EVL-05). A pass line
is registered by the commit that adds its file, and a result record names
that commit. `enos eval val-loss --pass-line registry/pass_lines/<gate>.toml`
judges a run by it, and refuses a line that is not committed, has
uncommitted edits, or was committed after the code the run trained on.

| File | Gate | Line | Registered |
| --- | --- | --- | --- |
| `g1.toml` | G1 | Validation loss at most 3.28 on the first 10,485,760 tokens of the FineWeb validation shard | 13 December 2026 |

G2, G3 and G4 have no file yet. Each is registered when its gate is prepared.
