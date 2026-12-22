# CodeMind V2 wiki

CodeMind V2 is an **offline fill-in-the-middle (FIM) code-completion model** for Python, Java,
JavaScript and TypeScript. It reads the code before and after the cursor and writes what is missing.
It has about 1.82B parameters and is built on
[Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B), continued from CodeMind V1.

V2 adds three things to V1:

| Addition | What it does |
|---|---|
| **Engram conditional memory** | 272M parameters of hashed lookup tables that recall common 2- and 3-token patterns |
| **Full attention in all 28 layers** | Replaces V1's 96-token window, with up to 12,000 tokens of training context |
| **Adapter experts in all 28 layers** | Four rank-8 experts per layer; a router picks two for each token |

```mermaid
flowchart LR
    D[("The Stack v2 +<br/>CommitPackFT")] --> C["FIM corpus<br/>241,640 examples"]
    V1["CodeMind V1"] --> S["SFT<br/>15,000 steps"]
    C --> S
    S --> M["V2 SFT model"]
    M --> P["Sample and test<br/>816 preference pairs"]
    P --> O["DPO study"]
    M --> B{"Benchmark<br/>and pick"}
    O --> B
    B -->|"best on held-out gaps"| R["Benchmark pick:<br/>the SFT model"]
    O -->|"two passes"| W[("Published weights<br/>on Hugging Face")]
    W --> L["Offline completion<br/>on a laptop"]
```

## Pages

| Page | What it covers |
|---|---|
| [[System Diagram]] | The whole system: data sources, training machine, artifacts and the developer's laptop |
| [[High-Level Design]] | Goals, components, deployment and the main design decisions |
| [[Low-Level Design]] | Decoder layer, Engram module, experts, classes, schemas and settings |
| [[Flow Diagrams]] | Each process step by step: corpus, SFT, pairs, rewards, DPO, benchmarks, inference |
| [[Code Description]] | Every file in the repository, and what its main functions and classes do |
| [[Running the Code]] | Setup and commands for each stage |
| [[Evaluation and Results]] | How V2 was tested, the scores and the limitations |

## Status

- Training, the DPO study, the 8-bit check and the benchmarks finished on 19 December 2026.
- Released on 23 December 2026. [Release page](https://su394611-del.github.io/Code-Mind-V2/release/) · [Weights on Hugging Face](https://huggingface.co/sudhanshu42844/codemind-v2-1.5b-dpo).
- **The published weights are the two-pass DPO version.** The benchmark picked the SFT version, which scored
  slightly higher at filling gaps (32.4% against 31.6%).
- V2 is best at filling gaps. It is much weaker than Qwen2.5-Coder-1.5B at writing whole functions;
  see [[Evaluation and Results]].

## License

CodeMind V2 is **source-available, for non-commercial use only**, because its preference training
used KodCode-V1, a dataset licensed for non-commercial use. The code is under PolyForm Noncommercial
1.0.0 and the weights are under CC BY-NC 4.0. CodeMind V2.1 will be fully open source.
