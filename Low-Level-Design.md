# Low-Level Design

Settings, formulas, classes and file formats behind CodeMind V2. For the overview, see
[[High-Level Design]].

## 1. Model

| Item | Value |
|---|---|
| Decoder | 28 layers, hidden size 1,536, 12 attention heads, 2 key-value heads |
| Attention | Full causal attention in every layer |
| Feed-forward | 1,536 → 8,960 → 1,536, shared by the adapter experts |
| Experts | 4 rank-8 adapters per layer, top-2 routing, 9,576,448 parameters in total |
| Engram | Before layers 2 and 6 (indices 1 and 5), 271,807,168 parameters, of which 268,639,936 are tables |
| Total | About 1.82B parameters |

### 1.1 One decoder layer

```mermaid
flowchart TB
    IN["Hidden state h<br/>1,536 values per token"] --> Q{"Layer index<br/>1 or 5?"}
    Q -- yes --> EG["Engram update<br/>h = h + engram(h)"]
    Q -- no --> H0["Attention input"]
    EG --> H0
    H0 --> N1["RMSNorm"]
    N1 --> AT["Full causal self-attention<br/>frozen in SFT"]
    AT --> R1(("+"))
    H0 -. "residual" .-> R1
    R1 --> N2["RMSNorm"]
    N2 --> UP["gate_proj and up_proj<br/>1,536 to 8,960, trained"]
    N2 --> RO["Router<br/>4 scores, keep top 2"]
    UP --> DN["down_proj<br/>8,960 to 1,536, trained"]
    UP --> AD["4 rank-8 adapters<br/>8,960 to 8 to 1,536"]
    RO -->|"softmax weights"| AD
    DN --> SUM(("+"))
    AD --> SUM
    SUM --> R2(("+"))
    R1 -. "residual" .-> R2
    R2 --> OUT["To the next layer"]
```

## 2. Engram memory (`codemind_engram.py`)

An independent implementation of the Engram module from
[Cheng et al., 2026](https://arxiv.org/abs/2601.07372).

```mermaid
flowchart TB
    ID["Token ids"] --> MAP["Token map<br/>lowercase, no accents, folded spaces"]
    MAP --> G2["Last 2 tokens"]
    MAP --> G3["Last 3 tokens"]
    G2 --> H2["8 hash heads"]
    G3 --> H3["8 hash heads"]
    H2 --> T["Read 16 table rows<br/>32 values each"]
    H3 --> T
    T --> E["Memory vector e<br/>512 values"]
    E --> K["Key: RMSNorm(W_K e)"]
    E --> V["Value: W_V e"]
    HS["Hidden state h"] --> QN["Query: RMSNorm(h)"]
    K --> GA["Gate a, between 0 and 1"]
    QN --> GA
    GA --> GV["Gated value v"]
    V --> GV
    GV --> CV["RMSNorm, causal convolution, SiLU<br/>kernel 4, dilation 3"]
    GV --> ADD(("+"))
    CV --> ADD
    HS --> ADD
    ADD --> NEW["Updated hidden state"]
```

With hidden size d = 1,536:

```
k = RMSNorm(W_K · e)          q = RMSNorm(h)
s = (q · k) / √d              a = sigmoid(sign(s) · √|s|)
v = a · (W_V · e)             h ← h + v + SiLU(Conv(RMSNorm(v)))
```

`W_V` and the convolution start at zero, so a new Engram module changes nothing until it is trained.

| Setting | Value |
|---|---|
| Hash | Multiply each token id by an odd constant, XOR the results, take the remainder by the table size |
| Tables | One per head, each with its own prime size just above 262,144; about 4.2 million rows per layer |
| Row size | 32 values |
| Decoding | Past tokens and convolution inputs are stored by position, so the KV cache can be cut back while typing |
| Not supported | Beam search, because it reorders the cache |

## 3. Adapter experts (`qwen_sparse_mlp.py`)

For each token `x`:

```
h      = act(gate(x)) * up(x)                 # shared intermediate, 8,960 values
y      = down(h)                              # shared output
s, idx = topk(router(x), k=2)                 # choose 2 of 4 experts
w      = softmax(s)
y'     = y + Σ_{e in idx} w_e · B_e(A_e(h))   # A_e: 8,960→8, B_e: 8→1,536, B_e starts at 0
```

All four adapters are computed and the unselected ones get weight 0. They are tiny, and this avoids
waiting for the GPU to report group sizes.

## 4. Model classes

```mermaid
classDiagram
    class Qwen2ForCausalLM {
        model: Qwen2Model
        lm_head: Linear
    }
    class Qwen2DecoderLayer {
        self_attn
        mlp
        engram
    }
    class SparseQwenAdapterMLP {
        base: Qwen2MLP
        router: Linear 1536 to 4
        adapters: 4 rank-8 pairs
        top_k: 2
        forward(hidden_states)
    }
    class EngramConfig {
        layer_ids: 1, 5
        max_ngram: 3
        heads_per_ngram: 8
        embed_per_ngram: 256
        table_size: 262144
        kernel_size: 4
        validate(num_layers)
    }
    class EngramTokenMap {
        token_map
        pad_id
        forward(input_ids)
    }
    class EngramLayer {
        table: Embedding
        key_proj: Linear
        value_proj: Linear
        conv_weight
        memory(hashes)
        forward(hidden_states, hashes)
    }
    class Int8Linear {
        qweight: int8
        scales: float32
        from_linear(linear)
        prepare(dtype)
        forward(x)
    }
    Qwen2ForCausalLM *-- "28" Qwen2DecoderLayer
    Qwen2ForCausalLM *-- EngramTokenMap
    Qwen2DecoderLayer *-- SparseQwenAdapterMLP
    Qwen2DecoderLayer o-- "layers 1 and 5" EngramLayer
    EngramLayer ..> EngramConfig
    SparseQwenAdapterMLP ..> Int8Linear : 8-bit mode
```

Engram is added with forward hooks: one on the model computes the hashes, and one on each Engram layer
adds the update. The Qwen2 code itself is not modified.

## 5. DPO package classes (`codemind_rlhf`)

```mermaid
classDiagram
    class PipelineConfig {
        language
        device: DeviceConfig
        data: DataConfig
        gen: GenerationConfig
        reward: RewardConfig
        dpo: DPOConfig
        load(path)
    }
    class Pipeline {
        phase_a(records)
        phase_b(csets)
        phase_c(scored)
        run()
    }
    class FimRecord {
        id
        language
        prefix
        suffix
        tests
        completion
        prompt()
    }
    class CandidateGenerator {
        generate_batch(records)
    }
    class CandidateSet {
        record
        candidates
    }
    class ExecutionReward {
        score(cset)
    }
    class Reward {
        static_ok
        tests_ok
        reward
        passing
    }
    class PreferencePair {
        preferred
        rejected
        to_dict()
    }
    Pipeline --> PipelineConfig
    Pipeline --> CandidateGenerator : phase A
    Pipeline --> ExecutionReward : phase B
    Pipeline ..> PreferencePair : phase C
    CandidateGenerator ..> CandidateSet
    CandidateSet *-- FimRecord
    ExecutionReward ..> Reward
    PreferencePair *-- FimRecord
```

## 6. Prompt format

```
<|repo_name|>{repository}
<|file_sep|>{other file}
{its code}
<|file_sep|>{current file}
<|fim_prefix|>{before}<|fim_suffix|>{after}<|fim_middle|>
```

The repository part is used in training and is added only while it fits in the 12,000-token limit.
The benchmarks used only the last line, so every model saw the same plain prompt.

## 7. Data formats

```mermaid
erDiagram
    SFT_EXAMPLE ||--o{ REPO_FILE : "repo_context"
    SFT_EXAMPLE {
        string prefix
        string middle
        string suffix
        string language
        string fim_mode
        string source
        string source_repo
        string source_path
    }
    REPO_FILE {
        string path
        string code
    }
    FIM_RECORD ||--o| PREFERENCE_PAIR : "gives at most one"
    FIM_RECORD {
        string id
        string language
        string prefix
        string suffix
        list tests
        string completion
    }
    PREFERENCE_PAIR {
        string preferred
        string rejected
        float preferred_reward
        float rejected_reward
    }
```

The diagram shows the fields in memory; both kinds of record are stored as JSON Lines, one per line.

## 8. SFT settings

| Setting | Value |
|---|---|
| Start | CodeMind V1 (after DPO), switched to full attention |
| Data | 241,640 examples: 79,914 Python, 45,254 Java, 89,171 JavaScript, 27,301 TypeScript |
| Trained | Feed-forward layers, routers, adapters and Engram: 1,437,438,656 parameters |
| Frozen | Attention, embeddings and normalization |
| Schedule | 15,000 steps of 16 examples (2 × 8 accumulation), 500 warm-up steps, cosine decay to 10% |
| Learning rates | Feed-forward 2e-5; routers, adapters and Engram projections 1e-4; Engram tables 5e-4 |
| Optimizer | AdamW, β (0.9, 0.95), gradient clipping at 1.0, DeepSpeed ZeRO-2, bf16 |
| Weight decay | 0.1 on the feed-forward weights, none on routers, adapters or Engram |
| Loss | Cross-entropy on the missing code and end token, plus 0.01 × router balance loss |
| Memory savings | Gradient checkpointing; only the scored positions (at most 1,024) reach the output layer |

## 9. DPO settings

| Setting | Value |
|---|---|
| Problems | 600 Python (KodCode); 386 Java, 397 JavaScript, 390 TypeScript (MBPP in MultiPL-E) |
| Left out | All HumanEval problems |
| Sampling | 16 answers, temperature 0.9, top-p 0.95, up to 320 tokens |
| Scores | Tests pass 1.0, tests fail 0.1, does not parse 0.0 |
| Pairs | 816: 196 Python, 168 Java, 225 JavaScript, 227 TypeScript; 775 for training, 41 held out |
| Objective | DPO, β = 0.1, against the frozen SFT model |
| Optimizer | AdamW, learning rate 5e-6, 16 pairs per update |
| Precision | Trained weights in 32-bit, reference in bf16 |

## 10. 8-bit weights (`codemind_int8.py`)

| Setting | Value |
|---|---|
| Converted | Attention and feed-forward projections: 196 matrices |
| Format | Symmetric 8-bit integers with one scale per 64 weights |
| Kept as they are | Engram, routers, adapters, embeddings and normalization |
| When | At load time, after the experts and Engram are in place |

## 11. Model files

Both versions use the same layout. The published DPO version stores `base/` in 32-bit.

| File | Content | Size |
|---|---|---|
| `base/model.safetensors` | Trained Qwen2 weights | 3.09 GB (SFT, bf16) or 6.17 GB (published DPO, 32-bit) |
| `moe.safetensors` | Routers and adapter experts, 32-bit | 38 MB |
| `engram.safetensors` | Tables, projections, hash constants and token map, 32-bit | 1.09 GB |

## 12. Benchmark method

| Setting | Value |
|---|---|
| Items | 3,642 per model: 1,000 held-out gaps, 1,600 from Real-FIM-Eval, 400 KodCode problems, 642 from HumanEval and MultiPL-E |
| Real-FIM-Eval filter | 1,046 of 8,441 four-language examples removed first, because their repository is in the training data |
| Prompt | Up to 4,096 tokens, keeping the code nearest the gap |
| Gap length | Reference answers of at most 128 tokens; models may write up to 160 |
| Coding tasks | Up to 384 new tokens, tests stopped after 20 seconds |
| Statistics | Wilson 95% intervals and exact two-sided McNemar tests on paired items, with no correction for multiple comparisons |

## 13. Engineering notes

| Symptom | Cause | Fix |
|---|---|---|
| Sampling took about 5 minutes per batch | The training export had the KV cache turned off, so every new token reread the whole prompt | Turn the cache on when loading. In a small test the answers were identical and about 25 times faster |
| All Java tests would fail | MultiPL-E's Java tests need the javatuples library | Install it, and check each language before using GPU time |
| Timed-out tests kept running | Only the parent process was stopped | Run each test in its own process group and stop the group |
| A few corpus rows were cut in two | Rare line-separator characters inside source files | The trainer and the benchmarks skip the broken rows |
