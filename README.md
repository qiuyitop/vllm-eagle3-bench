# vllm-eagle3-bench

> Project report: [`docs/eagle3_project_report.md`](docs/eagle3_project_report.md)  
> EAGLE-3 setup and run guide: [`docs/eagle3_setup.md`](docs/eagle3_setup.md)
> Experiment archive and run manifest: [`experiment_records/README.md`](experiment_records/README.md)
> Regenerated benchmark table: [`experiment_records/derived/benchmark_summary.csv`](experiment_records/derived/benchmark_summary.csv)
> Raw JSON reconciliation and discrepancies: [`experiment_records/derived/benchmark_reconciliation.md`](experiment_records/derived/benchmark_reconciliation.md)

A framework for evaluating **EAGLE-3 speculative decoding and adaptive k policies** with vLLM.

The project uses one fixed-policy run to collect draft acceptance traces, then replays candidate policies offline to analyze draft waste and estimate throughput with a simplified timing model. Since changing k can alter future acceptance, request completion points, and service batching, replay is a fixed-trajectory counterfactual estimate. It does not replace an online benchmark and cannot establish a real throughput gain.

## Background

Speculative decoding uses a smaller draft model to propose k tokens, which the target model verifies in one pass. A large k can waste draft work; a small k may leave acceleration potential unused. This project separates trace collection from offline policy analysis:

1. **Collect:** run with fixed `k=3` and `max-concurrency=1`; the observe hook records fields such as `num_drafts` and `num_accepted_tokens`.
2. **Analyze:** replay k policies over the recorded trace and estimate token throughput, wasted drafts, and k distribution with a simplified timing model.

## Workflow

```text
Install the observe hook (once per environment)
    ↓
Start vLLM with EAGLE-3 (for example, ./serve_k.sh 3)
    ↓
Run C=1 benchmark and collect observe logs
    ↓
Convert observe.jsonl to steps.jsonl
    ↓
Replay policies and inspect offline estimates
```

Use `./replay_existing.sh` or `python3 replay.py --steps ... --rules B3,R1,R2` to rerun analysis on existing step logs without starting vLLM.

## Repository layout

```text
vllm-eagle3-bench/
├── README.md
├── docs/
│   ├── eagle3_project_report.md
│   └── eagle3_setup.md
├── serve_k.sh                 # Start vLLM; k=0 disables speculation
├── run_bench.sh               # Run one vllm bench serve job
├── run_c1_replay.sh           # C=1 benchmark → conversion → replay
├── replay_existing.sh         # Replay existing step logs
├── install_observe_hook.py    # Install or remove the observe hook
├── observe_to_steps.py        # Convert observe logs to step logs
├── replay.py                  # Offline fixed-trajectory estimates
├── lib.py                     # Shared JSONL helpers
└── convert_datasets.py        # Convert supported datasets
```

Results default to `/root/autodl-tmp/datasets/week1_results/`, outside this repository.

## Requirements

| Item | Recorded setup |
|---|---|
| Python | 3.10+ |
| vLLM | 0.27.1; the observe hook targets this version |
| Virtual environment | `/root/autodl-tmp/venv` (edit scripts if needed) |
| Target model | `/root/autodl-tmp/models/LLM-Research--Meta-Llama-3.1-8B-Instruct/snapshots/master` |
| Draft model | `/root/autodl-tmp/models/Llama-3.1-8B-Instruct-eagle3` |

Override paths with `MODEL`, `DRAFT`, `TOKENIZER`, and `RESULT_DIR`. See [`docs/eagle3_setup.md`](docs/eagle3_setup.md) for the full configuration guide.

## Quick start

Install the observe hook once in the target environment:

```bash
source /root/autodl-tmp/venv/bin/activate
python3 install_observe_hook.py
```

Start the server in one terminal:

```bash
./serve_k.sh 3
```

Run a C=1 collection and replay in another terminal:

```bash
./run_c1_replay.sh alpaca
./run_c1_replay.sh mtbench
./run_c1_replay.sh humaneval
./run_c1_replay.sh gsm8k
```

For temperature 0.7, for example:

```bash
T=0.7 ./run_c1_replay.sh alpaca
```

The scripts keep datasets in separate result paths. The service must already be running before launching the benchmark.

## Replay policies

The default rules are `B3,R1,R2old,R2,U`.

| Rule | Description |
|---|---|
| **B3** | Fixed-k baseline; uses the recorded k (typically 3) |
| **R1** | Increase k by 2 after full acceptance; otherwise decrease by 1, bounded to 1–3 |
| **R2old** | Apply R1; cap k at 2 for temperature ≥0.5; turn speculation off after a weak recent window |
| **R2** | Apply R1; at high temperature cap k at 2 and turn off after a weak window; at lower temperature keep k≥1 |
| **U** | Oracle upper bound that sets k to the observed acceptance length; uses future information and is not deployable |

`accept_len` is the number of accepted draft tokens in a step (`0..k_used`).

> **Interpretation boundary:** after a policy changes k, future acceptance lengths and request step counts can change. Replay still reuses later `accept_len` values from the collection policy, usually fixed k=3. Treat its output as a fixed-trajectory estimate. `replay_summary.json` records the estimate type, timing assumptions, and warning. Do not mix estimated `est_tok_s` with measured vLLM throughput. Oracle U is only an idealized upper bound.

## Timing model and outputs

The model uses:

- `k_try = 0`: `step_time_ms = t_ar`
- `k_try > 0`: `step_time_ms = k_try × t_draft + t_verify`
- Defaults: `t_ar = 17.5 ms`, `t_draft = 2.1 ms`, `t_verify = 17.5 ms`

Override values with `--t-ar-ms`, `--t-draft-ms`, and `--t-verify-ms`. These are model estimates, not measured token rates.

`replay_summary.csv/json` report requests, steps, generated tokens (including the bonus token), wasted drafts, unused accepted positions, estimated token/s, mean k, and off steps. Each policy also writes per-request JSONL details.

## Datasets

`convert_datasets.py` creates JSONL prompts for vLLM:

```bash
python3 convert_datasets.py alpaca
python3 convert_datasets.py gsm8k humaneval
python3 convert_datasets.py mtbench_chat
python3 convert_datasets.py all
```

| Dataset | Input | Output | Prompts |
|---|---|---|---:|
| `alpaca` | `datasets/alpaca/raw` (HF Dataset) | `datasets/alpaca/alpaca_vllm.jsonl` | 160 |
| `gsm8k` | `datasets/gsm8k/raw` (HF Dataset) | `datasets/gsm8k/gsm8k_vllm.jsonl` | 160 |
| `humaneval` | `datasets/humaneval/HumanEval.jsonl` | `datasets/humaneval/humaneval_vllm.jsonl` | 164 |
| `mtbench_chat` | `datasets/mt_bench/mt_bench_prompts.jsonl` | `datasets/mt_bench/mtbench_chat_vllm.jsonl` | 160 |

## Important limitations

1. vLLM 0.27.1 does not support `stats_reporting_level`; `serve_k.sh` omits it by default.
2. The observe hook modifies the installed vLLM source at `vllm/v1/spec_decode/metrics.py`. Recheck it after upgrades; use `--undo` before switching versions.
3. Clean step-level traces currently require C=1. At higher concurrency, observe may contain batch-level rows that the converter skips.
4. Without `output_lens`, each observe row is treated as a separate request, so request-level curves are unreliable. The normal `run_c1_replay.sh` flow passes the benchmark JSON automatically.
5. Offline replay throughput is an estimate. Use the `run_bench.sh` result JSON for measured throughput.
