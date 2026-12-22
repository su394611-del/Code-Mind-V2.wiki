# System Diagram

The whole CodeMind V2 system on one page. For the parts and the reasons behind them, see
[[High-Level Design]].

## 1. System context

Who and what CodeMind V2 talks to.

```mermaid
flowchart TB
    Dev(["Developer"])
    CM["CodeMind V2<br/>offline code completion"]
    Src[("Public training data<br/>The Stack v2, CommitPackFT")]
    Tst[("Problems with tests<br/>KodCode, MultiPL-E MBPP")]
    Base["Starting model<br/>CodeMind V1, from Qwen2.5-Coder-1.5B"]
    Bench[("Benchmarks<br/>Real-FIM-Eval, KodCode, HumanEval")]

    Dev <-->|"code around the cursor,<br/>missing code back"| CM
    Src -->|"training examples"| CM
    Tst -->|"pass or fail signal"| CM
    Base -->|"initial weights"| CM
    Bench -->|"scores"| CM
```

## 2. System-level architecture

Training and evaluation run on one rented GPU machine. Completion runs on the developer's computer.
The model folder is the only thing that crosses between them.

```mermaid
flowchart TB
    subgraph SRC["Data sources"]
        direction LR
        ST[("The Stack v2<br/>50,000 repositories")]
        CP[("CommitPackFT<br/>real commits")]
        KC[("KodCode-V1<br/>Python problems")]
        MP[("MultiPL-E MBPP<br/>Java, JS, TS problems")]
    end

    subgraph GPU["Training machine: one AMD Instinct MI300X, 192 GB"]
        direction TB
        COR["Corpus builder<br/>build_v2_sft_corpus.py"]
        SFT["SFT trainer<br/>sft_deepspeed.py"]
        PRB["Problem builder<br/>build_dpo_v2.py"]
        GEN["Answer sampler<br/>generate.py"]
        RUN["Test runner<br/>reward.py"]
        DPO["DPO trainer<br/>train_dpo.py"]
        BEN["Benchmark suite<br/>bench_v2.py"]
    end

    subgraph ART["Model folders"]
        direction LR
        A1[("SFT model")]
        A2[("DPO models<br/>one and two passes")]
    end

    subgraph LAP["Developer computer, offline"]
        direction LR
        REL[("Downloaded model<br/>base + MoE + Engram")]
        RT["Local runtime<br/>run_moe_fim.py"]
        SRCF["Source file<br/>with a gap"]
    end

    ST --> COR
    CP --> COR
    COR --> SFT --> A1
    KC --> PRB
    MP --> PRB
    PRB --> GEN
    A1 --> GEN --> RUN --> DPO --> A2
    A1 -. "frozen reference" .-> DPO
    A1 --> BEN
    A2 --> BEN
    BEN --> PICK["Benchmark pick:<br/>SFT model"]
    A2 -->|"two-pass version"| HUB[("Hugging Face<br/>codemind-v2-1.5b-dpo")]
    HUB -->|"download once"| REL
    REL --> RT
    SRCF --> RT
    RT -->|"filled gap"| SRCF
```

## 3. What is stored where

```mermaid
flowchart LR
    subgraph F["One model folder"]
        B["base/<br/>Qwen2 weights and tokenizer"]
        M["moe.safetensors<br/>routers and experts"]
        E["engram.safetensors<br/>tables, projections, token map"]
    end
    B --> L["Loader"]
    M --> L
    E --> L
    L --> X["Complete CodeMind V2"]
    B -. "loaded alone" .-> Y["Incomplete model:<br/>no experts, no memory"]
```

All three parts are needed. Loading only `base/` with `AutoModelForCausalLM` gives no error, but it
drops the experts and the memory.

## 4. Trust boundary

```mermaid
flowchart LR
    subgraph LOCAL["Stays on the developer's computer"]
        C["Private code"] --> P["Prompt"] --> I["CodeMind V2"] --> S["Suggestion"]
    end
    subgraph NET["Uses the network"]
        T["Training on public data"]
        W["One-time copy of the model folder"]
    end
    T --> W --> I
```

Inference loads local files only (`local_files_only=True`), so completing code sends nothing out.
