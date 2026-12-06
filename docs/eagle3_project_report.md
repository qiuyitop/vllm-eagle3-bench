# EAGLE-3 Speculative Decoding: Project Report

**Version:** Compiled from the available experiment records  
**Recorded environment:** Llama-3.1-8B-Instruct + EAGLE-3, vLLM 0.27.1  
**Main service comparison:** maximum concurrency C=16, temperature T=0, fixed speculative length k=3 unless stated otherwise

## Abstract

This project studies throughput, latency, and acceptance behavior of EAGLE-3 speculative decoding across tasks and service conditions, and explores adaptive speculative length policies. In the available C=16 service benchmarks, k=3 increased output throughput over the no-speculation baseline by approximately 80%, 89%, 67%, and 36% on mtbench_chat, HumanEval, GSM8K, and Alpaca, respectively. Acceptance rates and per-position acceptance also varied across tasks.

The project also replays step traces collected at C=1. Under a simplified timing model, R1 reduces wasted draft tokens relative to fixed k=3, while estimated throughput is roughly unchanged or slightly lower. This is an offline estimate, not a measurement of an online adaptive policy.

In one set of high-temperature mtbench records, P99 TTFT was about 5.6–5.8 seconds for k=2 and k=3, versus about 220 ms for k=0. This suggests that queueing or scheduling may be relevant to the tail-latency behavior. The records were not collected as randomized, repeated, controlled trials, so they do not establish a causal mechanism or a general deployment rule.

## 1. Research questions

1. Do EAGLE-3 service gains vary by task type?
2. How do fixed k=2 and k=3 compare on the measured tasks?
3. Can step-level adaptation reduce wasted drafts while improving throughput?
4. Can the high-temperature TTFT tail behavior be explained by acceptance rate or speculative length?

This report distinguishes three evidence types: C=16 vLLM benchmark metrics are **measured service results**; C=1 replay tok/s values are **model estimates**; explanations about task predictability, queueing, and deployment are **interpretations or hypotheses**.

## 2. Experimental setup and data sources

- **Model and engine:** Llama-3.1-8B-Instruct, EAGLE-3, vLLM 0.27.1. The version is stated in the project records; the notebook's `pip install vllm transformers --upgrade` command does not pin it.
- **Main comparison:** C=16, T=0, k=0 (no speculation) versus k=3; 160 successful requests per recorded run.
- **Tasks:** mtbench_chat (conversation), HumanEval (code), GSM8K (math), and Alpaca (instruction following).
- **Depth comparisons:** k=2 and k=3 records for mtbench_chat and Alpaca; Alpaca also has a k=0 baseline.
- **Concurrency sweep:** no-speculation mtbench at C=1, 2, 4, 8, 12, 16, 20, 24, 28, and 32.
- **Step replay:** fixed-k=3, C=1 acceptance traces converted to steps and replayed with B3, R1, R2, and other rules. Default timing parameters are `t_ar=t_verify=17.5 ms` and `t_draft=2.1 ms`.
- **Reproduction code:** the repository includes `serve_k.sh`, `run_bench.sh`, `install_observe_hook.py`, `observe_to_steps.py`, and `replay.py`. The README documents model paths and environment overrides.

The project folder did not include all raw benchmark JSON files, per-request TTFT logs, or C=1 step logs referenced by the notes. Values below are transcribed from the supplied text records and have not all been independently recomputed from raw files.

## 3. Measured service results: T=0, C=16, k=3

| Dataset | No-spec output tok/s | EAGLE-3 output tok/s | Throughput change | EAGLE-3 acceptance rate | Mean accepted length | EAGLE-3 mean TPOT (ms) |
|---|---:|---:|---:|---:|---:|---:|
| mtbench_chat | 849.99 | 1532.87 | +80% | 51.75% | 2.55 | 9.34 |
| HumanEval | 809.23 | 1528.49 | +89% | 50.79% | 2.52 | 9.51 |
| GSM8K | 859.60 | 1436.57 | +67% | 40.83% | 2.22 | 10.39 |
| Alpaca | 902.68 | 1228.19 | +36% | 29.13% | 1.87 | 12.08 |

Throughput change is calculated as EAGLE-3 output tok/s divided by the corresponding baseline. Each recorded task run contains 160 requests; mean output length is approximately 187–255 tokens. These are single-run summaries without confidence intervals across repeated runs.

### Per-position acceptance

| Dataset | Position 0 | Position 1 | Position 2 |
|---|---:|---:|---:|
| mtbench_chat | 71.04% | 50.19% | 34.04% |
| HumanEval | 68.59% | 49.86% | 33.92% |
| GSM8K | 59.82% | 39.14% | 23.52% |
| Alpaca | 48.28% | 25.40% | 13.72% |

**Observation:** In these measurements, tasks with higher acceptance also show larger throughput gains. This is consistent with the hypothesis that task predictability affects speculative decoding gains. However, input/output lengths, scheduling, and run-to-run variation are potential confounders; four task-level measurements do not establish causality.

### Throughput comparison

The chart shows measured service output throughput at T=0 and C=16. It contains benchmark measurements only; offline replay estimates are excluded.

```mermaid
xychart-beta
    title "T=0, C=16: Output throughput (tok/s)"
    x-axis [mtbench, HumanEval, GSM8K, Alpaca]
    y-axis "tok/s" 0 --> 1700
    bar "No speculation" [850, 809, 860, 903]
    bar "EAGLE-3 k=3" [1533, 1528, 1437, 1228]
```

## 4. Fixed speculative-length comparisons

### mtbench_chat, T=0, C=16

| k | Output tok/s | Mean TTFT (ms) | P99 TTFT (ms) | Mean TPOT (ms) | Acceptance rate | Mean accepted length |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1407.56 | 166.80 | 1060.83 | 10.11 | 61.21% | 2.22 |
| 3 | 1532.87 | 163.21 | 988.30 | 9.34 | 51.75% | 2.55 |

For the recorded mtbench_chat configuration, k=3 produced about 9% higher output throughput than k=2. Although k=3 has a lower acceptance-rate percentage, it accepts more tokens per speculation step on average. Acceptance rate alone is therefore insufficient to determine end-to-end efficiency.

### Alpaca, T=0, C=16

| k | Output tok/s | Mean TTFT (ms) | P99 TTFT (ms) | Mean TPOT (ms) | Acceptance rate | Mean accepted length |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 902.68 | 68.09 | 100.48 | 17.43 | — | — |
| 2 | 1211.01 | 67.80 | 106.18 | 12.28 | 37.27% | 1.75 |
| 3 | 1228.19 | 72.58 | 121.60 | 12.08 | 29.13% | 1.87 |

Output throughput differs by about 1.4% between k=2 and k=3. In this run, reducing depth did not provide a substantial throughput advantage. This does not establish that k=2 is preferable for all open-ended instruction workloads.

## 5. Concurrency sweep: no-speculation mtbench

| Maximum concurrency C | Output tok/s | Mean TTFT (ms) | P99 TTFT (ms) |
|---:|---:|---:|---:|
| 1 | 59.60 | 35.20 | 56.81 |
| 2 | 116.87 | 51.43 | 70.04 |
| 4 | 231.32 | 52.55 | 69.34 |
| 8 | 454.75 | 55.89 | 112.61 |
| 12 | 650.43 | 64.08 | 179.69 |
| 16 | 849.99 | 70.61 | 206.02 |
| 20 | 852.94 | 818.00 | 2286.30 |
| 24 | 861.02 | 1542.78 | 3817.11 |
| 28 | 851.19 | 2301.52 | 4754.66 |
| 32 | 844.46 | 3060.99 | 4800.13 |

**Observation:** In this run, output throughput largely plateaued above C=16 while mean and P99 TTFT rose substantially. This indicates limited marginal throughput from additional concurrency under this particular workload, alongside increased queueing delay. It is a single observation for a specific hardware and scheduler configuration, not a universal concurrency threshold.

### Concurrency and TTFT tail latency

This chart shows the single-run no-speculation mtbench sweep, using P99 TTFT. It should not be interpreted as a fixed concurrency limit for other hardware.

```mermaid
xychart-beta
    title "No-speculation mtbench: concurrency vs. P99 TTFT"
    x-axis "Maximum concurrency C" [1, 2, 4, 8, 12, 16, 20, 24, 28, 32]
    y-axis "P99 TTFT (ms)" 0 --> 5000
    line [57, 70, 69, 113, 180, 206, 2286, 3817, 4755, 4800]
```

## 6. High-temperature mtbench records

| k | Temperature | Output tok/s | Median TTFT (ms) | Mean TTFT (ms) | P99 TTFT (ms) | Mean TPOT (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.7 | 840.57 | 54.82 | 72.68 | 220.50 | 17.77 |
| 2 | 0.7 | 1136.56 | 68.03 | 602.86 | 5576.98 | 10.53 |
| 3 | 0.7 | 1189.65 | 70.69 | 624.69 | 5768.55 | 9.80 |

The primary k=3 record is from 2026-08-24 at T=0.7 and C=16; the k=0 and k=2 comparisons were rerun on 2026-09-08. A separate 2026-09-07 k=3, T=0.7 file may be useful for acceptance-rate analysis, but the notes flag its TTFT distribution as suspiciously similar to an earlier T=0 run. It is excluded from high-temperature P99 and throughput conclusions.

**Cautious interpretation:** P99 TTFT is in the multi-second range for k=2 and k=3, while k=0 is much lower. This suggests that reducing depth to k=2 did not eliminate the tail in this test and that service queueing/scheduling deserves investigation. Because the key runs were collected on different dates without repeated randomized controls, they do not prove that high temperature causes queueing or that disabling speculation will always fix tail latency. Treat this as an observation to validate.

## 7. C=1 offline replay: adaptive k

Replay uses acceptance lengths from fixed-k=3 traces to simulate how policies change the attempted speculative length. R1 increases k after full acceptance and decreases it otherwise, bounded to 1–3. The timing model uses fixed autoregressive, draft, and verification times. It excludes dynamic batching, concurrency interactions, scheduling overhead, controller-switching costs, and changes to the acceptance distribution caused by a different policy.

### T=0 summary

| Dataset | Fixed k=3 wasted drafts/step | R1 wasted drafts/step | Fixed k=3 estimated tok/s | R1 estimated tok/s | Oracle U estimated tok/s |
|---|---:|---:|---:|---:|---:|
| Alpaca | 2.14 | 1.18 | 78.0 | 79.8 | 96.2 |
| GSM8K | 1.77 | 1.04 | 93.8 | 92.7 | 111.1 |
| HumanEval | 1.49 | 0.93 | 105.5 | 103.3 | 121.5 |
| mtbench | 1.46 | 0.96 | 107.0 | 103.1 | 122.7 |

**Scope of conclusion:** Under this replay and timing model, R1 reduces wasted drafts per step by about 34%–45%, while estimated throughput changes by roughly -4% to +2%. This supports the observation that less draft waste does not necessarily mean higher speed. It does not establish the cost or throughput of online R1.

At T=0.7, the old R2 rule can turn speculation off after a weak window and remain off; a later probing variant can re-enable it, but both are offline simulations on the same class of logs. These results are useful as policy failure cases, not as online controller performance.

Oracle U sets each attempted depth from the acceptance length observed afterward. It uses future information and is an idealized upper bound, not a deployable policy.

## 8. Reproduction status

### 8.1 Environment and service

The README specifies Python 3.10+ and vLLM 0.27.1, with paths configurable through variables such as `MODEL`, `DRAFT`, `TOKENIZER`, and `RESULT_DIR`. A reproducible run should record GPU model/count, driver and CUDA, Python and PyTorch versions, exact vLLM commit or wheel, model revision, full launch command, GPU utilization/memory, sampling settings, and benchmark command.

`install_observe_hook.py` modifies source code inside the vLLM installation. Before replay collection, preserve the patch, original-file hash, and undo/restore procedure; recheck compatibility when changing vLLM versions.

### 8.2 Data conversion and replay

The main flow is: prepare datasets with `convert_datasets.py`; start vLLM at a selected k; run `run_bench.sh` or `run_c1_replay.sh`; convert C=1 observations to step logs with `observe_to_steps.py`; and summarize policies with `replay.py`.

At concurrency greater than 1, the converter may skip batch-level observe rows, so step replay should currently use C=1 data only. `output_lens` is used to reconstruct request boundaries; without it, request-level curves are unreliable. Archive the benchmark JSON, observe JSONL, converted steps JSONL, replay parameters, and outputs.

### 8.3 Availability of raw data

This report was compiled from two text notes and the repository documentation. The project directory did not include every referenced result file (for example, step logs and some benchmark JSON files under `week1_results`). The tables are traceable to the supplied notes, but have not all been independently recomputed from raw files. Before publication or public release, map each table value to its source file and field and include a run manifest.

## 9. Limitations and threats to validity

1. **Single runs and statistical uncertainty:** Main tables lack repeated trials, confidence intervals, and significance analysis.
2. **Incomplete hardware/version details:** Model and vLLM version are recorded, but GPU, driver, CUDA, power state, and all launch settings are not fully documented.
3. **Workload comparability:** Dataset content and input/output lengths differ, potentially confounding task-type comparisons.
4. **Run order and time:** High-temperature k=0/2/3 records come from different dates; machine and service state may have changed.
5. **Tail-latency causality:** Per-request queueing, scheduling, prefill/decode breakdowns, and synchronized repeated controls are unavailable, so the cause of high P99 is unknown.
6. **Offline replay extrapolation:** Changing k can alter future acceptance and request step counts. A fixed-k=3 trace is not the true counterfactual trajectory of another policy; the timing model also omits continuous-batching interactions.
7. **Concurrency trace limitations:** At C>1, observe does not provide clean per-request step traces, limiting concurrent policy replay.
8. **Excluded anomalous file:** One high-temperature record is marked unsuitable for P99/throughput conclusions. Preserve and disclose the exclusion decision alongside the raw file.

## 10. Conclusion

On the recorded machine, model, vLLM version, and workloads, EAGLE-3 k=3 increased output throughput in single C=16, T=0 runs across all four datasets, by approximately 36%–89%. Acceptance behavior and measured gains differed across tasks. On the measured mtbench_chat setup, k=3 outperformed k=2; on Alpaca, their throughput was similar.

C=1 offline replay shows that R1 can reduce wasted drafts without a stable estimated throughput gain. The current rule is therefore better characterized as a waste-control policy than as a demonstrated throughput optimizer. High-temperature mtbench records show high P99 for k=2/k=3 and lower P99 for k=0, but the evidence is insufficient to identify the mechanism or recommend a universal deployment policy.

The most defensible current conclusion is: **Measured EAGLE-3 gains vary by workload; the best fixed depth can be task-dependent; replaying fixed-k traces does not prove that adaptive policies improve real service throughput; and the high-temperature tail-latency observation requires controlled repeated experiments.**

## Appendix: Key files

- Experiment workflow and scripts: `README.md`
- EAGLE-3 configuration: `docs/eagle3_setup.md`
- Observe-to-step conversion: `observe_to_steps.py`
- Offline replay: `replay.py`
- Hook installation/removal: `install_observe_hook.py`
- Dataset conversion: `convert_datasets.py`
