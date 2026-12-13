# Third-party notices

This file records everything in the repository that comes from another
project, and the licence of every dataset and model the project uses
(SRS NFR-11). Update it in the same commit that adds the material.

## Code included from other projects

None. All code in this repository was written for it.

When a piece is copied or ported, add an entry here with: the project, the
files it went into, the licence, and the full copyright and permission notice.
Copying needs the project owner's agreement first (see CLAUDE.md).

## Files included from other projects

### GPT-2 tokenizer vocabulary

| | |
| --- | --- |
| Files | `src/cassandra_enos/tokenizer/assets/gpt2/encoder.json` and `vocab.bpe`, unmodified |
| From | OpenAI's GPT-2 release, [github.com/openai/gpt-2](https://github.com/openai/gpt-2). Downloaded on 1 December 2026 from OpenAI's public storage (`openaipublic.blob.core.windows.net/gpt-2/encodings/main/`) |
| Used for | The tokenizer of gates G1 and G2 (SRS FR-DAT-01) |
| Integrity | Checked on every load against the SHA-256 values in `src/cassandra_enos/tokenizer/gpt2.py`, which are the values the tiktoken library also expects |
| Licence | Modified MIT License, reproduced below and kept beside the files as `LICENSE` |

```
Modified MIT License

Software Copyright (c) 2019 OpenAI

We don’t claim ownership of the content you create with GPT-2, so it is yours to do with as you please.
We only ask that you use GPT-2 responsibly and clearly indicate your content was created using GPT-2.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included
in all copies or substantial portions of the Software.
The above copyright notice and this permission notice need not be included
with content created by the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE
OR OTHER DEALINGS IN THE SOFTWARE.
```

## Projects used as references only

These were read for their published recipes and results. No code was copied
from them.

| Project | Used for |
| --- | --- |
| [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) | The public speedrun recipes and the records behind gates G1 and G2 |
| [llm.c](https://github.com/karpathy/llm.c) | The layout of its token shard files, written by `dev/data/fineweb.py`: a header of 256 32-bit integers, then the token ids as 16-bit integers. The FineWeb shards of gates G1 and G2 are in that layout. The reader in `src/cassandra_enos/data/shards.py` was written for this repository |
| [nanochat](https://github.com/karpathy/nanochat) | The depth-based sizing idea, the record behind gate G3, the reference chat pipeline |
| Muon (Jordan et al., 2024) | The optimizer's published description, including the coefficients of its Newton-Schulz iteration. The implementation in `src/cassandra_enos/optim/muon.py` was written for this repository |

## Datasets, tokenizers and models

The licence of each one must be recorded here before it is used. A dataset
manifest without a licence is refused by the data pipeline.

| Item | Used for | Licence | Recorded on |
| --- | --- | --- | --- |
| Synthetic English corpus, `data/synthetic-english` | CPU tests and the benchmark | Apache-2.0. Generated for this repository by `tools/make_synthetic_corpus.py` | 1 December 2026 |
| GPT-2 tokenizer vocabulary | Gates G1 and G2 | Modified MIT License, see above | 1 December 2026 |
| FineWeb, as GPT-2 token ids: the Hugging Face dataset `kjj0/fineweb10B-gpt2` at revision `889765ea1f903759787add96995d81171b632d0c`, named shard by shard in `data/fineweb10b-gpt2/manifest.toml` | Gates G1 and G2: training and validation tokens | The shards: MIT, by the dataset's card. The source text is the dataset `HuggingFaceFW/fineweb`, under the Open Data Commons Attribution License (ODC-By) 1.0, and its use is also subject to the CommonCrawl Terms of Use. No shard is kept in this repository | 13 December 2026 |
| ClimbMix | Candidate corpus for the Enos pretraining run | Not yet recorded. Not downloaded or used | |

## Software dependencies

Dependencies are installed from the lock file (`uv.lock`) and are not copied
into this repository. Each keeps its own licence in its distribution. The
direct ones are PyTorch, NumPy, safetensors and tiktoken.
