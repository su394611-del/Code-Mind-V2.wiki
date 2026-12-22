# Evaluation and Results

How CodeMind V2 was tested and what it scored. The benchmark code is `codemind-rlhf/bench_v2.py`.
More analysis is on the [research page](https://su394611-del.github.io/codemind/v2/).

> **Which version is this?** In sections 2 and 3, "CodeMind V2" is the SFT version, which the benchmark
> picked. The [published weights](https://huggingface.co/sudhanshu42844/codemind-v2-1.5b-dpo) are the two-pass DPO version. Its scores are in section 4.

## 1. Tests

Every model got the same prompts, greedy decoding and full attention.

| Test | Items | Measures | Notes |
|---|---|---|---|
| Held-out repositories | 1,000 | Exact match, edit similarity | Used to choose the release candidate, so it is a development set |
| Real-FIM-Eval, "add" | 1,600 | Exact match, edit similarity, perplexity | Repositories in V2's training data were removed first |
| KodCode, held out | 400 | Tests passed | Python; not used in training |
| HumanEval, 4 languages | 642 | Tests passed | Not clean: V1's preference training used these problems |

## 2. Filling gaps

| Model | Held-out exact | Held-out similarity | Real-FIM exact | Real-FIM similarity | Real-FIM perplexity (lower is better) |
|---|---|---|---|---|---|
| **CodeMind V2** | **32.4%** | **72.4%** | 3.5% | **42.6%** | 1.433 |
| Qwen2.5-Coder-1.5B | 28.1% | 59.4% | **4.1%** | 38.2% | **1.254** |
| CodeMind V1 | 10.4% | 56.8% | 1.8% | 37.4% | 1.818 |

- On held-out repositories, V2 filled 115 gaps that Qwen missed and Qwen filled 72 that V2 missed (p = 0.002).
- On Real-FIM-Eval, the exact-match difference between V2 and Qwen is not significant (p = 0.28).

### Held-out repositories by language

| Language | CodeMind V2 | Qwen2.5-Coder-1.5B | CodeMind V1 |
|---|---|---|---|
| JavaScript | 37.2% | 27.2% | 6.8% |
| Java | 34.8% | 32.4% | 15.6% |
| TypeScript | 32.8% | 27.6% | 9.6% |
| Python | 24.8% | 25.2% | 9.6% |

## 3. Writing whole functions

| Model | KodCode | HumanEval, 4 languages |
|---|---|---|
| CodeMind V2 | 12.8% | 14.3% |
| **Qwen2.5-Coder-1.5B** | **44.0%** | **29.6%** |
| CodeMind V1 | 15.2% | 17.8% |

V2 is much weaker than its base model here. The correct solutions have a median of 9 lines, and V2
usually stops after one. Use V2 to complete code, not to write functions from a description.

## 4. V2 versions

| Version | Held-out exact | Real-FIM exact | KodCode | HumanEval |
|---|---|---|---|---|
| **SFT, 16-bit (benchmark pick)** | 32.4% | 3.5% | 12.8% | 14.3% |
| SFT, 8-bit | 33.0% | 3.4% | 12.8% | 14.6% |
| DPO, one pass | 32.2% | 3.6% | 14.2% | 18.4% |
| **DPO, two passes (published)** | 31.6% | 3.6% | 13.5% | 16.7% |

DPO did not improve gap filling, so it was not selected. The 8-bit version scored within one point of
the 16-bit version on all four tests.

## 5. Limitations

- **Engram's own effect is not isolated.** Memory, attention, context, experts and data changed together.
- **V1 was tested with full attention**, but was trained with a 96-token window, which may lower its score.
- **Laptop speed and memory are not measured.** The benchmarks ran on a data-center GPU.
- **One training run.** Other random seeds could give different results.
- **No comparison with Cursor or Codex.**
