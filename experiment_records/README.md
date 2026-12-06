# Experiment Records Archive

This folder is a curated copy of the supplied experiment materials. The original Desktop source folder was left unchanged.

## Layout

- `source_archives/`: original compressed archives, retained unchanged.
- `source_notes/`: copies of the setup notebooks and written experiment notes.
- `raw/week1_c1_replay/`: extracted C=1 trace and replay archive.
- `raw/week1_results_20260907/`: extracted benchmark and replay results archive.
- `metadata/file_inventory.csv`: file sizes and SHA-256 checksums for archived inputs and extracted files.
- `metadata/run_manifest.csv`: one row per benchmark JSON found in the extracted archives. Values parsed from filenames/JSON are marked as partially inferred; unknown hardware and launch settings are blank.
- `metadata/run_manifest_template.csv`: blank template for future controlled runs.

## Provenance and handling

The archives and source notes are preserved as received. Extracted files are copies for convenient inspection. Do not edit files under `raw/`; place cleaned, transformed, or re-analyzed outputs in a separate derived-results folder and record the script/command used.

The historical records do not consistently include GPU model, driver/CUDA, PyTorch, exact vLLM build, model revision, GPU memory utilization, max context, warm-up, or run order. The project notes state vLLM 0.27.1 and describe the main C=16 setup, but this does not prove every archived run used identical settings. Verify against each notebook or service log before treating a run as a controlled comparison.

`run_manifest.csv` is an inventory, not a claim that missing values are known. See the `source_confidence` and `notes` columns. For new runs, copy the template and fill every field that applies, using `unknown` only when the value cannot be recovered.

## Derived benchmark table

`derived/benchmark_summary.csv` is generated from the extracted `week1_results_20260907` benchmark JSON files by `derived/build_benchmark_summary.py`. It includes throughput, latency, acceptance, request counts, timestamps, and source paths. TTFT/TPOT percentiles use stored summary fields where available; otherwise they are computed from per-request arrays (stored in seconds and converted to milliseconds). The flagged `mtbench_k3_t07_c16` record remains in the table with an explicit quality note.

Regenerate it from the repository root with:

```bash
python3 experiment_records/derived/build_benchmark_summary.py
```
