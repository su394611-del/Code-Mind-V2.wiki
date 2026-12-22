# High-Level Design

How CodeMind V2 is built, chosen and run. See [[System Diagram]] for the whole system on one page
and [[Low-Level Design]] for settings and module detail.

## 1. Goals

| Goal | Design consequence |
|---|---|
| **Private by design** | Completions run offline; code never leaves the developer's machine |
| **Built for the cursor** | The task is to fill the gap between the code before and after it |
| **See the whole file** | Full attention and up to 12,000 tokens, instead of V1's 96-token window and 512-token examples |
| **Small enough for a laptop** | About 1.82B parameters, with an 8-bit mode |
| **Measured openly** | Every result says whether the test is clean, and lost tests are reported |

## 2. Components

```mermaid
flowchart TB
    subgraph DATA["Data"]
        BC["Corpus builder<br/>build_v2_sft_corpus.py"]
        GP["Gap sampler<br/>prepare_fim_corpus.py"]
        BD["DPO problem builder<br/>build_dpo_v2.py"]
    end
    subgraph MODEL["Model"]
        QW["Qwen2 decoder<br/>28 layers, full attention"]
        EN["Engram memory<br/>codemind_engram.py"]
        MO["Adapter experts<br/>qwen_sparse_mlp.py"]
    end
    subgraph TRAIN["Training"]
        SF["SFT trainer<br/>sft_deepspeed.py"]
        PI["Pair pipeline<br/>pipeline.py"]
        TD["DPO trainer<br/>train_dpo.py"]
    end
    subgraph CHECK["Evaluation"]
        BE["Benchmark suite<br/>bench_v2.py"]
    end
    subgraph SERVE["Local use"]
        I8["8-bit weights<br/>codemind_int8.py"]
        RM["Runner<br/>run_moe_fim.py"]
    end

    GP --> BC --> SF
    QW --> SF
    EN --> SF
    MO --> SF
    BD --> PI
    SF --> PI --> TD
    SF --> BE
    TD --> BE
    BE --> I8 --> RM
```

| Component | Responsibility | Runs on |
|---|---|---|
| Corpus builder | Turns repositories and commits into FIM examples, split by repository | CPU |
| Engram memory | Looks up recurring 2- and 3-token patterns before decoder layers 2 and 6 | GPU, with the model |
| Adapter experts | Four small experts in each layer; a router picks two per token | GPU, with the model |
| SFT trainer | DeepSpeed training, checkpoint every 1,000 steps | One MI300X |
| Pair pipeline | Samples answers, runs their tests and keeps pass-versus-fail pairs | GPU for sampling, CPU for tests |
| DPO trainer | Trains on those pairs against the frozen SFT model | One MI300X |
| Benchmark suite | Same prompts for every model, confidence intervals, paired tests | One MI300X |
| Local runner | Loads the three model parts and fills one gap | Developer computer |

## 3. Training stages

```mermaid
flowchart LR
    subgraph S1["1. Data"]
        A["Repositories<br/>and commits"] --> B["241,640<br/>examples"]
    end
    subgraph S2["2. SFT"]
        C["Start from V1,<br/>add Engram and experts"] --> D["15,000 steps,<br/>about 11 hours"]
    end
    subgraph S3["3. DPO study"]
        E["1,773 problems,<br/>28,368 answers"] --> F["816 pairs"] --> G["1 or 2 passes"]
    end
    subgraph S4["4. Selection"]
        H["Compare on<br/>1,000 held-out gaps"] --> I["SFT model wins"]
    end
    B --> C
    D --> E
    D --> H
    G --> H
```

The rule for choosing the release candidate was set before the benchmark ran: the highest exact match
on held-out repositories. SFT scored 32.4%, one-pass DPO 32.2% and two-pass DPO 31.6%. The first two
are 2 items in 1,000 apart, so they are effectively tied.

The [published weights](https://huggingface.co/sudhanshu42844/codemind-v2-1.5b-dpo) are the two-pass DPO version, not the SFT version that this rule picked.

## 4. Deployment

```mermaid
flowchart LR
    subgraph REPO["GitHub"]
        CODE["Code-Mind-V2<br/>code and wiki"]
        WEB["GitHub Pages<br/>V2 website"]
    end
    subgraph VM["GPU machine, only while training"]
        DOCK["ROCm PyTorch container"]
        DOCK --> SH1["run_sft_v2.sh"]
        DOCK --> SH2["run_dpo_v2.sh"]
        DOCK --> SH3["run_bench_v2.sh"]
        SH1 --> CK[("Checkpoints<br/>and logs")]
        SH2 --> CK
        SH3 --> CK
    end
    subgraph PC["Developer computer"]
        MF[("Model folder")] --> RUN["run_moe_fim.py"]
    end
    CODE --> DOCK
    CK -->|"download, check SHA-256"| UP["Publisher's computer"]
    UP -->|"two-pass DPO version"| HF[("Hugging Face<br/>weights and release page")]
    HF -->|"download once"| MF
    CODE --> RUN
    CODE --> WEB
```

The GPU machine is deleted after the run, so the model and logs are downloaded and checked first.

## 5. Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Engram memory | Recurring patterns can be looked up instead of recomputed | Adds 272M parameters; its own effect is not isolated yet |
| Full attention everywhere | A gap often depends on an import or type far from the cursor | More computation on long files than V1's window |
| Experts in all layers | More capacity for 9.6M extra parameters | A little extra work per token |
| Freeze attention in SFT | Protects what the model already knows about reading code | Attention cannot adapt to the longer context |
| Start from V1 | Keeps V1's fill-in-the-middle training | Also keeps V1's habit of stopping after one line |
| Tests as the judge | Pass or fail is objective and needs no labeling | Works only for problems that come with tests |
| Pick by held-out repositories | Closest to the real job of inline completion | Does not reward writing whole functions |

## 6. Open questions

- How much of the gain comes from Engram alone.
- Speed and memory use on a laptop.
- How to recover whole-function writing, where Qwen2.5-Coder-1.5B is far ahead (44.0% against 12.8% on KodCode).
