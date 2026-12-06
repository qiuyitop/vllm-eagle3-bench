# Raw JSON Reconciliation

Generated from `experiment_records/derived/benchmark_summary.csv`. The archive contains 22 benchmark JSON records; the table below selects the recorded EAGLE-3 k=3, T=0, C=16 task runs.

| Dataset | Run timestamp | Output tok/s | Mean TTFT ms | P99 TTFT ms | Acceptance % | Accepted length | Completed / failed |
|---|---|---:|---:|---:|---:|---:|---:|
| alpaca | 20260907-143614 | 1221.79 | 70.72 | 103.96 | 29.01 | 1.87 | 160 / 0 |
| gsm8k | 20260907-143442 | 1422.25 | 82.90 | 173.93 | 40.83 | 2.22 | 160 / 0 |
| humaneval | 20260907-143319 | 1511.73 | 102.34 | 266.39 | 50.47 | 2.51 | 164 / 0 |
| mtbench | 20260907-143205 | 1568.61 | 91.94 | 265.35 | 51.70 | 2.55 | 160 / 0 |

## Reconciliation notes

- These are the values in the archived JSON files, not values copied from the manually curated notes. The JSON files are the source for this table.
- The archive contains EAGLE-3 k=3 benchmark JSON for these task rows, but no matching k=0 baseline JSON for the same runs. Therefore this archive alone cannot reproduce the baseline speedup percentages in the report.
- The archived `mtbench_k3_t0_c16.json` reports 1568.61 output tok/s and 265.35 ms P99 TTFT. The written results note reports 1532.87 tok/s and 988.30 ms for the selected T=0 record. This is a material mismatch; the note says the latter came from an earlier summary. Find and archive that original JSON before choosing which result to cite.
- HumanEval, GSM8K, and Alpaca also differ modestly from the curated summary values. Preserve both provenance paths and identify the exact source run for the final report.
- The archive JSON includes exact run timestamp, request counts, output throughput, TTFT/TPOT arrays and EAGLE acceptance metrics. It does not record GPU model, driver/CUDA, full launch flags, or enough provenance to resolve all discrepancies.

The complete row-level table, including C=1/C=8/C=16 and T=0/T=0.7 records, is [`benchmark_summary.csv`](benchmark_summary.csv).
