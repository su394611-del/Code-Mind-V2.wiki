# Code Description

What each file in [Code-Mind-V2](https://github.com/su394611-del/Code-Mind-V2) does. Keep the `codemind`
and `codemind-rlhf` folders side by side: `codemind-rlhf` imports the model code from `codemind/offline`.

```mermaid
flowchart LR
    subgraph DAT["codemind/data"]
        DS["download_stack_v2.py"]
        DD["download_v2_datasets.py"]
    end
    DS -. "data files" .-> BC
    DD -. "data files" .-> BC
    subgraph OFF["codemind/offline"]
        PF["prepare_fim_corpus.py"] --> BC["build_v2_sft_corpus.py"]
        TS["fim_training_state.py"] --> SD["sft_deepspeed.py"]
        ST["sft_tpu.py<br/>shared helpers"] --> SD
        QM["qwen_sparse_mlp.py"] --> SD
        EG["codemind_engram.py"] --> SD
        QM --> RM["run_moe_fim.py"]
        EG --> RM
        I8["codemind_int8.py"] --> RM
    end
    subgraph RL["codemind-rlhf"]
        CM["codemind_model.py"] --> GE["generate.py"] --> PL["pipeline.py"]
        RW["reward.py"] --> PL
        PA["pairs.py"] --> PL
        CM --> TD["train_dpo.py"]
        CM --> BE["bench_v2.py"]
        RW --> BE
    end
    QM --> CM
    EG --> CM
    I8 --> BE
```

Solid arrows point from a module to the code that uses it. Dotted arrows show downloaded data.

## 1. `codemind/data`: dataset downloads

| File | What it does | Main parts |
|---|---|---|
| `download_stack_v2.py` | Streams The Stack v2 file list, reads the file contents from Software Heritage's S3 bucket, and writes one repository per line. It can be stopped and started again | `keep`, `make_fetch`, `repo_files`, `main` |
| `download_v2_datasets.py` | Downloads CommitPackFT, Real-FIM-Eval (evaluation only) and KodCode-V1 from Hugging Face | `download`, `main` |

`download_stack_v2.py` keeps only permissively licensed Python, Java, JavaScript and TypeScript files, and
skips vendored and generated ones. AWS keys come from environment variables or a CSV file you point to;
they are never printed.

## 2. `codemind/offline`: data, model and SFT

### Used by V2

| File | What it does | Main parts |
|---|---|---|
| `build_v2_sft_corpus.py` | Builds the V2 training set from The Stack v2 and CommitPackFT | `stack_samples`, `commit_sample`, `repo_context`, `capped_quotas`, `Buckets` |
| `prepare_fim_corpus.py` | Chooses gaps in source files; V2 uses its sampler and its secret filter | `choose_gap`, `block_body`, `candidate_windows` |
| `codemind_engram.py` | Engram conditional memory: hashing, tables, gate, saving and loading | `EngramConfig`, `EngramLayer`, `ngram_hashes`, `install_engram`, `load_engram` |
| `qwen_sparse_mlp.py` | Routed adapter experts around each feed-forward layer | `SparseQwenAdapterMLP`, `install_sparse_mlps`, `install_from_moe_file` |
| `sft_deepspeed.py` | The V2 trainer for AMD and NVIDIA GPUs | `build_model`, `trainable`, `keep_scored_positions`, `write_export`, `main` |
| `fim_training_state.py` | Reads training files by byte offset, so a run can resume exactly | `FIMShards`, `checkpoint_identity` |
| `codemind_int8.py` | Converts decoder projections to 8-bit | `make_int8_linear`, `quantize_linears` |
| `run_moe_fim.py` | Loads a CodeMind model and fills one gap in a file | `load_moe_model`, `load_moe_weights`, `full_attention_config` |
| `run_sft_v2.sh`, `run_sft_v2_docker.sh` | Install, build the corpus, then train; the second runs it in a ROCm container | – |
| `training_eta.py` | Reads the log and shows progress and time left | – |

### Kept from V1

| File | What it does |
|---|---|
| `sft_tpu.py` | V1's Cloud TPU trainer. V2 still uses its prompt encoder, batch builder and learning-rate schedule |
| `export_tpu_checkpoint.py` | Merges TPU checkpoint shards into one model folder |
| `train_moe_router.py`, `train_moe_router_xla.py` | Train only the routers and experts, on a GPU or a TPU |
| `cuda_bpe.py` | Counts tokens on the GPU while preparing data |
| `run_fim.py` | Runs the original Qwen model in GGUF format through llama.cpp |

### How the main modules work

**`build_v2_sft_corpus.py`.** Reads repositories in parallel and takes at most 16 files from each.
For every file it picks one gap, then adds up to about 4,000 tokens of other files from the same
repository, starting with the same folder. For commits, the code the commit added becomes the gap.
A hash of the repository name decides the split, so a repository is never in both sets. Examples are
spread over 64 buckets on disk and each bucket is shuffled, which gives a full shuffle without loading
everything into memory.

**`codemind_engram.py`.** `build_token_map` gives similar tokens one shared id. `ngram_hashes` turns the
last two and three ids into 16 row numbers. `EngramLayer.forward` reads those rows, computes the gate
and returns the update. `install_engram` attaches it all to a Qwen2 model with forward hooks.

**`sft_deepspeed.py`.** Loads V1, switches it to full attention, installs the experts and Engram, and
freezes everything except the feed-forward layers and the new parts. A hook sends only the scored
positions to the 151,936-word output layer, which cuts the largest memory cost. Checkpoints store the
data position, and `--resume` refuses to continue if the settings have changed.

**`run_moe_fim.py`.** Loads `base/`, adds the experts from `moe.safetensors`, then adds
`engram.safetensors` if it is in the same folder. It can run in 8-bit, 4-bit or full precision.

## 3. `codemind-rlhf`: preference training and benchmarks

### Package `codemind_rlhf`

| File | What it does | Main parts |
|---|---|---|
| `__main__.py` | Command line: `data`, `pairs`, `train`, `eval`, `all` | `main` |
| `config.py` | All settings as one typed tree, loaded from JSON | `PipelineConfig`, `DPOConfig` |
| `data.py` | Problem format and loaders | `FimRecord`, `load_dataset` |
| `build_dpo_v2.py` | Builds the V2 problem sets and checks every KodCode solution first | `to_fim`, `check`, `build_python`, `build_mbpp` |
| `multipl_e.py` | Java, JavaScript and TypeScript problems from MultiPL-E | `to_records`, `build` |
| `codemind_model.py` | Loads and saves the three-part CodeMind model | `load_model`, `save_model`, `resolve` |
| `generate.py` | Samples answers for each problem | `CandidateGenerator`, `CandidateSet` |
| `reward.py` | Checks syntax, runs the tests and scores each answer | `ExecutionReward`, `Reward` |
| `pairs.py` | Turns scores into best-against-worst pairs | `build_pairs`, `PreferencePair` |
| `pipeline.py` | Runs sampling, scoring and pairing in order | `Pipeline` |
| `train_dpo.py` | DPO training with TRL | `run_dpo` |
| `eval.py` | Pass rate on held-out problems | `evaluate` |
| `check_env.py` | Confirms that all four languages can run tests before GPU time is spent | `main` |
| `xla_gen.py`, `hf_datasets.py`, `download_fim.py`, `sample_data.py` | TPU sampling, dataset adapters and sample data | – |

### Scripts and settings

| File | What it does |
|---|---|
| `bench_v2.py` | The benchmark suite. Commands: `run`, `pick`, `report` |
| `run_dpo_v2.sh` | Sets up the test tools, waits for SFT, builds pairs, then trains DPO |
| `run_bench_v2.sh` | Trains the one-pass DPO model, then benchmarks every model |
| `run_dpo_v2_docker.sh`, `run_bench_v2_docker.sh` | The same two steps in a ROCm container |
| `config-*-v2.json`, `config-all-v2-1pass.json` | V2 settings. The other config files are for V1, TPUs and tests |
| `tests/test_pipeline.py` | Quick tests of the pipeline; no GPU or weights needed |

### How the main modules work

**`build_dpo_v2.py`.** Turns a KodCode solution into a problem by removing part of the function body.
A problem is kept only if the real solution passes its tests and an empty `pass` fails them, so weak
tests are dropped. No HumanEval problem is written.

**`reward.py`.** Writes a small program for each answer, compiles it if needed, and runs the tests in a
separate process with a time limit. If the limit is reached, the whole process group is stopped.

**`codemind_model.py`.** A plain Transformers load would drop the experts and Engram without an error.
This module loads all three parts, checks that their shapes match, and saves them in the same layout.

**`bench_v2.py`.** Writes one fixed task list so every model answers the same items. `pick` looks only at
held-out repositories. `report` adds Wilson 95% intervals and exact McNemar tests.

## 4. Not in this repository

- **Model weights.** They are on [Hugging Face](https://huggingface.co/sudhanshu42844/codemind-v2-1.5b-dpo), with a small loader, `codemind_v2.py`.
- **Datasets, generated pairs and logs.**
- **The VS Code extension.** It is in the [V1 repository](https://github.com/su394611-del/Code-Mind),
  under `offline/vscode-fim`.
