# EAGLE-3 Setup and Run Guide

This guide consolidates the Llama-3.1-8B-Instruct + EAGLE-3 configuration used in this project. It is based on the setup notebook, project scripts, and recorded benchmarks. Details absent from the source material are identified as missing rather than assumed.

## 1. Recorded configuration

| Item | Recorded setting |
|---|---|
| Target model | `LLM-Research/Meta-Llama-3.1-8B-Instruct` (ModelScope); example path `/root/autodl-tmp/models/LLM-Research--Meta-Llama-3.1-8B-Instruct/snapshots/master` |
| EAGLE-3 draft | `RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3`; example path `/root/autodl-tmp/models/Llama-3.1-8B-Instruct-eagle3` |
| Inference engine | vLLM 0.27.1 (the hook and experiment records target this version) |
| Python | 3.10+; virtual environment `/root/autodl-tmp/venv` |
| Tensor parallelism | Target TP=1; draft TP=1 |
| Maximum context | 4096 tokens |
| Maximum sequences | 16 for the main C=16 experiments |
| GPU memory utilization | 0.85 for the main benchmark setup |
| EAGLE method | `eagle3`; commonly k=3, with k=2 comparisons |
| Port / served name | 8000 / `llama-3.1-8b` |
| Benchmark | 160 prompts (164 for HumanEval), `/v1/completions`, `--skip-chat-template` |

The notebook also contains trial commands using `gpu-memory-utilization=0.95`, an 8192-token context, or no `max-num-seqs`. The main comparisons use 4096, 16, and 0.85 as listed above. Do not mix these configurations when reproducing a result.

## Setup and experiment flow

```mermaid
flowchart LR
    A[Create Python environment] --> B[Download target model]
    B --> C[Download EAGLE-3 draft]
    C --> D[Start vLLM server]
    D --> E[Run vLLM benchmark]
    D --> F[Optional: install observe hook]
    F --> G[Collect C=1 step traces]
    G --> H[Convert to steps.jsonl]
    H --> I[Replay policies as offline estimates]
```

## 2. Create the environment

The setup notebook uses:

```bash
python -m venv /root/autodl-tmp/venv
source /root/autodl-tmp/venv/bin/activate
python -m pip install --upgrade pip
pip install vllm transformers
```

**Reproducibility note:** these commands do not pin dependency versions, so a later installation may resolve to different packages. The project records use vLLM 0.27.1. For a reproducible run, use the matching version and save `python --version`, `pip freeze`, PyTorch/CUDA versions, and GPU model. The notebook does not record the complete GPU, driver, or CUDA configuration; these remain gaps.

Check the environment:

```bash
python -c 'import vllm; print(vllm.__version__)'
python -c 'import torch; print(torch.cuda.is_available(), torch.version.cuda)'
```

## 3. Download the models

The target model is downloaded from ModelScope in the notebook:

```bash
pip install modelscope
python - <<'PY'
from modelscope import snapshot_download
path = snapshot_download(
    "LLM-Research/Meta-Llama-3.1-8B-Instruct",
    cache_dir="/root/autodl-tmp",
)
print(path)
PY
```

The draft model uses the Hugging Face repository specified in the notebook:

```bash
export HF_ENDPOINT=https://hf-mirror.com
hf download RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3 \
  --local-dir /root/autodl-tmp/models/Llama-3.1-8B-Instruct-eagle3
```

Confirm that both local model directories exist. Record each model repository and revision/commit, or save checksums for the weight files. The example cache paths may differ across machines.

## 4. Start the server

The project script accepts k=0 to disable speculation and k=2/3 to set the EAGLE-3 draft length:

```bash
./serve_k.sh 3
```

Equivalent main experiment settings:

```bash
vllm serve "$MODEL" \
  --served-model-name llama-3.1-8b \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --max-num-seqs 16 \
  --port 8000 \
  --gpu-memory-utilization 0.85 \
  --speculative-config '{"method":"eagle3","model":"/root/autodl-tmp/models/Llama-3.1-8B-Instruct-eagle3","num_speculative_tokens":3,"draft_tensor_parallel_size":1}'
```

Override model paths if needed:

```bash
MODEL=/path/to/target DRAFT=/path/to/eagle3 ./serve_k.sh 3
```

Do not add `stats_reporting_level` to the vLLM 0.27.1 main configuration. The step-level observe hook is installed separately by `install_observe_hook.py`. Verify the vLLM version and back up the original file before installing the hook; recheck compatibility after upgrading vLLM.

## 5. Run a benchmark

After the server is ready, use a second terminal:

```bash
DATASET=mtbench K=3 T=0 C=16 ./run_bench.sh
```

Supported datasets are `mtbench`, `humaneval`, `gsm8k`, and `alpaca`. For a no-speculation baseline and EAGLE-3 comparison:

```bash
DATASET=mtbench K=0 T=0 C=16 ./run_bench.sh
DATASET=mtbench K=3 T=0 C=16 ./run_bench.sh
```

The script calls `vllm bench serve` with `/v1/completions` and `--skip-chat-template`, and saves summary and detailed results. Results default to `/root/autodl-tmp/datasets/week1_results/`; override this with `RESULT_DIR`. Make sure the dataset JSONL path matches `DATA_PATH` in the script.

## 6. Collect step traces and replay policies

For C=1 step-level traces, install the observe hook as described in the project README, then run `run_c1_replay.sh <dataset>` with k=3 and C=1. This collects a fixed-policy trace, converts it to `steps.jsonl`, and runs offline analysis.

Replay reuses future acceptance lengths from the collection policy. It is therefore a fixed-trajectory estimate, not an online adaptive-policy benchmark. At concurrency above 1, the current converter cannot produce clean per-request step traces; do not treat logs with skipped batch rows as complete concurrent traces.

## 7. Archive these details for every run

To make results reproducible and auditable, save at least:

- Date, host/GPU model and count, memory, driver, CUDA, PyTorch, Python, and vLLM versions.
- Target/draft model repositories and revisions; complete server and benchmark commands.
- Dataset version, prompt count, temperature, k, maximum concurrency, warm-up procedure, and run order.
- Raw benchmark JSON, detailed request results, observe JSONL, converted steps JSONL.
- If the hook is installed, its patch diff, original-file backup details, and undo procedure.

Repeat each configuration and alternate run order where possible. Most historical numbers included with this project are single-run records; preserve that limitation when reporting them.
