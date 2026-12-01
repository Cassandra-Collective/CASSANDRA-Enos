# Third-party notices

This file records everything in the repository that comes from another
project, and the licence of every dataset and model the project uses
(SRS NFR-11). Update it in the same commit that adds the material.

## Code and files included from other projects

None. All code in this repository was written for it.

When a piece is copied or ported, add an entry here with: the project, the
files it went into, the licence, and the full copyright and permission notice.
Copying needs the project owner's agreement first (see CLAUDE.md).

## Projects used as references only

These were read for their published recipes and results. No code was copied
from them.

| Project | Used for |
| --- | --- |
| [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) | The public speedrun recipes and the records behind gates G1 and G2 |
| [nanochat](https://github.com/karpathy/nanochat) | The depth-based sizing idea, the record behind gate G3, the reference chat pipeline |

## Datasets, tokenizers and models

The licence of each one must be recorded here before it is used. Nothing has
been downloaded or used yet.

| Item | Used for | Licence | Recorded on |
| --- | --- | --- | --- |
| FineWeb | Gates G1 and G2: training and validation text | Not yet recorded | |
| ClimbMix | Candidate corpus for the Enos pretraining run | Not yet recorded | |
| GPT-2 tokenizer vocabulary | Gates G1 and G2 | Not yet recorded | |

## Software dependencies

Dependencies are installed from the lock file (`uv.lock`) and are not copied
into this repository. Each keeps its own licence in its distribution.
