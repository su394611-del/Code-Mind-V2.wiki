# Running the Code

How to use the published model, and how to run each training stage. File descriptions are in
[[Code Description]].

## Use the published model

You do not need to train anything. The [weights](https://huggingface.co/sudhanshu42844/codemind-v2-1.5b-dpo) are about 7.3 GB.

```bash
pip install torch transformers==5.27.1 safetensors huggingface_hub
hf download sudhanshu42844/codemind-v2-1.5b-dpo --local-dir codemind-v2
cd codemind-v2
python codemind_v2.py                    # demo
python codemind_v2.py my_file.py --int8  # my_file.py contains one <FILL> marker
```

If Windows does not recognize `hf`, use Python instead:

```powershell
python -c "from huggingface_hub import snapshot_download as d; d('sudhanshu42844/codemind-v2-1.5b-dpo', local_dir='codemind-v2')"
```

The model has three parts and needs all of them. Loading only `base/` with Transformers leaves out the
experts and the memory. The sections below are for training your own version.

## 1. Get the code and test it

This needs no GPU or model weights.

```bash
git clone https://github.com/su394611-del/Code-Mind-V2.git
cd Code-Mind-V2/codemind-rlhf
python -m pip install pytest
python -m pytest tests -q
```

## 2. Order of the stages

```mermaid
flowchart LR
    A["1. Corpus"] --> B["2. SFT"] --> C["3. DPO"] --> D["4. Benchmarks"]
    B --> E["Fill a gap"]
    C --> E
```

The V2 shell scripts expect a Linux machine with an AMD GPU, ROCm PyTorch, and both folders under `/root`:

```
/root/codemind/          from codemind/
/root/codemind-rlhf/     from codemind-rlhf/
```

## 3. Download the data and build the corpus

You need a Hugging Face account that has accepted the terms of The Stack v2, and AWS keys for reading
file contents from Software Heritage's S3 bucket.

> **Before a large download:** The Stack v2's dataset card says bulk download needs an agreement with
> Software Heritage and INRIA (datasets@softwareheritage.org). Each file also keeps its own license.

```bash
cd /root/codemind
pip install -U datasets huggingface_hub "smart_open[s3]" boto3
hf auth login
export AWS_ACCESS_KEY_ID=...  AWS_SECRET_ACCESS_KEY=...
python data/download_v2_datasets.py                  # CommitPackFT, Real-FIM-Eval, KodCode-V1
python data/download_stack_v2.py --max-repos 2000    # small trial; V2 used 50,000 repositories
```

The files go to `codemind/data/v2`. Never commit your AWS keys. Then build the corpus:

```bash
cd /root/codemind
python offline/build_v2_sft_corpus.py --limit-repos 200 --out /tmp/try     # small trial
python offline/build_v2_sft_corpus.py                                      # full corpus
```

## 4. Fine-tune (SFT)

```bash
bash /root/codemind/offline/run_sft_v2.sh
python3 /root/codemind/offline/training_eta.py      # progress and time left
```

The script installs packages, downloads CodeMind V1 as the starting model, builds the corpus if it is
missing, and trains. Run it again after an interruption and it resumes from the last checkpoint.
Result: `checkpoints/codemind_sft_engram/final`.

The V2 run took about 11 hours on one MI300X. To train less, set `STEPS`, for example
`STEPS=2000 bash /root/codemind/offline/run_sft_v2.sh`.

## 5. Preference training (DPO)

> **Warning:** this stage and the benchmarks run code written by the model. The tests run in separate
> processes with a time limit, but that is not a security sandbox. Use a disposable machine with no
> private data on it.

```bash
cd /root/codemind-rlhf
python3 -m codemind_rlhf.multipl_e --out-dir data
python3 -m codemind_rlhf.build_dpo_v2 --kodcode ../codemind/data/v2/kodcode-v1/data --python 600
bash run_dpo_v2.sh --check      # tests the tools only
bash run_dpo_v2.sh
```

KodCode-V1 is licensed for non-commercial use. Result: `checkpoints/codemind-dpo-v2`.

## 6. Benchmarks

```bash
bash /root/codemind-rlhf/run_bench_v2.sh
```

This also needs `bench-kodcode.jsonl` and `fim-python-he.jsonl` in `codemind-rlhf/data`. They are
datasets, so they are not in the repository. Results are written to `/root/codemind/bench_v2/RESULTS.md`.

## 7. Fill a gap with a model you trained

With a trained model folder, mark the gap in a file with `<FILL>` and run:

```bash
cd /root/codemind
python offline/run_moe_fim.py \
  --checkpoint checkpoints/codemind_sft_engram/final/base \
  --moe-weights checkpoints/codemind_sft_engram/final/moe.safetensors \
  --quantization 8bit my_code.py
```

`engram.safetensors` is loaded automatically from the same folder as `moe.safetensors`.

## 8. Common problems

| Symptom | Cause | Fix |
|---|---|---|
| "CodeMind offline/ folder not found" | The two folders are not side by side | Move them, or set `CODEMIND_OFFLINE` to the `offline` folder |
| Weak output, no error | Only `base/` was loaded | Load all three parts with `run_moe_fim.py` or `codemind_model.load_model` |
| Every Java test fails | The javatuples library is missing | Run `run_dpo_v2.sh --check`, which installs it |
| "The checkpoint needs the same Base, data…" | Settings changed since the checkpoint | Use the original settings, or start in a new output folder |
