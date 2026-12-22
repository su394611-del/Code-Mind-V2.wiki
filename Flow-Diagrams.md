# Flow Diagrams

Each CodeMind V2 process, step by step. The design behind them is in [[High-Level Design]] and
[[Low-Level Design]].

## 1. End to end

```mermaid
flowchart TD
    A[("The Stack v2 and CommitPackFT")] --> B["build_v2_sft_corpus.py"]
    B --> C[("241,640 training examples<br/>4,700 validation examples")]
    V["CodeMind V1"] --> D
    C --> D["sft_deepspeed.py<br/>15,000 steps"]
    D --> E[("SFT model<br/>base + MoE + Engram")]
    P[("KodCode and MBPP problems")] --> F["build_dpo_v2.py"]
    F --> G["Sample 16 answers each"]
    E --> G
    G --> H["Run the tests"]
    H --> I[("816 pairs")]
    I --> J["train_dpo.py<br/>one pass and two passes"]
    E -. "frozen reference" .-> J
    J --> K[("Two DPO models")]
    E --> L["bench_v2.py"]
    K --> L
    L --> M{"Best exact match on<br/>held-out repositories"}
    M --> N["Benchmark pick:<br/>SFT model"]
    K -->|"two passes"| Q[("Published on<br/>Hugging Face")]
    N --> O["Check again in 8-bit"]
```

## 2. Building the SFT corpus

```mermaid
flowchart TD
    S[("The Stack v2<br/>repositories")] --> F{"Usable file?<br/>right language, not generated,<br/>under 200 KB, no secrets"}
    F -- no --> X["Skip"]
    F -- yes --> G["Choose one gap"]
    G --> G1["Rest of a line: 30%"]
    G --> G2["1 to 4 lines: 30%"]
    G --> G3["Block body: 25%"]
    G --> G4["Span inside a line: 15%"]
    G1 --> CT["Add other files from the repository<br/>same folder first"]
    G2 --> CT
    G3 --> CT
    G4 --> CT
    C[("CommitPackFT<br/>commits")] --> CM["Code the commit added<br/>becomes the gap"]
    CT --> SP["Split by repository<br/>about 2% for validation"]
    CM --> SP
    SP --> BA["Balance languages<br/>at most 35% of each source"]
    BA --> SH["Full shuffle through<br/>64 buckets on disk"]
    SH --> OUT[("part-*.jsonl<br/>and manifest.json")]
```

## 3. One SFT step

```mermaid
sequenceDiagram
    autonumber
    participant D as FIMShards
    participant T as sft_deepspeed.py
    participant M as Model
    participant O as DeepSpeed and AdamW
    loop 8 micro-steps
        D->>T: 2 examples from the saved position
        T->>T: Build prompt: repository files, before, after, gap
        T->>T: Pad to the longest example, rounded up to 256
        T->>M: Forward pass in bf16, full attention
        M->>M: Send only the scored positions to the output layer
        M-->>T: Gap loss and router balance loss
        T->>O: Backward pass (gap loss + 0.01 × balance loss)
    end
    O->>O: Clip gradients to 1.0, update weights
    alt Every 1,000 steps
        T->>M: Measure validation loss
        T->>T: Save a checkpoint with the data position
    end
```

## 4. Making preference pairs

```mermaid
sequenceDiagram
    autonumber
    participant P as Pipeline
    participant G as CandidateGenerator
    participant R as ExecutionReward
    participant X as python, node, tsc, javac
    P->>P: Load the problems for one language
    loop Batches of 16 problems (phase A)
        P->>G: Prompts
        G-->>P: 16 answers per problem
    end
    loop Every answer (phase B)
        P->>R: Answer
        R->>R: Syntax check
        opt Syntax is valid
            R->>X: Run the tests, 15-second limit
            X-->>R: Exit code
        end
        R-->>P: Score 1.0, 0.1 or 0.0
    end
    P->>P: Keep best and worst answer if one passed (phase C)
    P->>P: Write the pairs file for this language
```

## 5. Scoring one answer

```mermaid
flowchart TD
    A["Answer"] --> B{"Does it parse?"}
    B -- no --> S0["Score 0.0"]
    B -- yes --> C["Write a test program<br/>to a temporary folder"]
    C --> D["Run it in its own process group"]
    D --> E{"Finished within<br/>15 seconds?"}
    E -- no --> K["Stop the whole group"] --> S1["Score 0.1"]
    E -- yes --> F{"Exit code 0?"}
    F -- no --> S1
    F -- yes --> S2["Score 1.0"]
    S0 --> P{"Did any answer to<br/>this problem pass?"}
    S1 --> P
    S2 --> P
    P -- no --> Z["No pair"]
    P -- yes --> W{"Is the worst score<br/>below the best?"}
    W -- no --> Z
    W -- yes --> Y["Pair: best against worst"]
```

957 of the 1,773 problems gave no pair.

## 6. DPO training

```mermaid
flowchart TD
    A[("816 pairs")] --> B["Split 95 / 5<br/>775 train, 41 held out"]
    M[("SFT model")] --> P["Policy<br/>32-bit, trained"]
    M --> R["Reference<br/>bf16, frozen"]
    B --> T["TRL DPOTrainer<br/>β 0.1, learning rate 5e-6"]
    P --> T
    R --> T
    T --> E["Check held-out pairs<br/>after each pass"]
    E --> Q{"More passes?"}
    Q -- yes --> T
    Q -- no --> S["save_model()"]
    S --> O[("base/ + moe.safetensors<br/>+ engram.safetensors")]
```

## 7. Benchmark and selection

```mermaid
flowchart TD
    T["Build one fixed task list<br/>3,642 items"] --> L["For each model:<br/>same prompts, greedy decoding"]
    L --> G["Gap tasks<br/>held-out repositories, Real-FIM-Eval"]
    L --> C["Coding tasks<br/>KodCode, HumanEval"]
    G --> GS["Exact match, edit similarity,<br/>perplexity"]
    C --> CS["Run the tests"]
    GS --> D[("Results per item")]
    CS --> D
    D --> P["pick: held-out repositories only"]
    P --> B["Release candidate"]
    B --> I["Run it again in 8-bit"]
    D --> R["report: 95% intervals and<br/>paired McNemar tests"]
    I --> R
    R --> F[("RESULTS.md")]
```

## 8. Filling a gap offline

```mermaid
sequenceDiagram
    autonumber
    actor U as Developer
    participant R as run_moe_fim.py
    participant F as Model folder
    participant M as CodeMind V2
    U->>R: File with one gap marker
    R->>F: Load base/ and tokenizer
    R->>F: Add moe.safetensors
    R->>F: Add engram.safetensors
    opt --quantization 8bit
        R->>M: Convert 196 projections to 8-bit
    end
    R->>R: Split at the marker and build the prompt
    R->>M: Generate up to 128 tokens, greedy
    M-->>R: Tokens until a stop token
    R-->>U: Missing code
```

## 9. Memory lookup while decoding

```mermaid
flowchart TD
    A["Read the prompt"] --> B["Store compressed tokens and<br/>convolution inputs by position"]
    B --> C["Hash the last 2 and 3 tokens,<br/>read the tables, add the update"]
    C --> D["Generate one token"]
    D --> E{"Stop token?"}
    E -- no --> B
    E -- yes --> F["Show the suggestion"]
    F --> G["User keeps typing"]
    G --> H["Cut the KV cache back to<br/>the unchanged part"]
    H --> I["Reuse stored positions,<br/>read only the changed tokens"]
    I --> B
```

Keeping the stored values by position lets the cache be cut back without reading the whole prompt again.
