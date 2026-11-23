# TRAM Relation Audit

A reproducibility bundle for a full-census audit of option repair in the TRAM temporal-relation benchmark. It contains the experiment runner, scorer, and original analysis files for three independent local model runs.

**102,457 items per condition** · **4 conditions** · **409,828 evaluation requests per model**

[Results](#results) · [Verify the files](#verify-the-files) · [Reproduce a run](#reproduce-a-run) · [License and data](#license-and-data)

## Results

| LM Studio model ID | Condition summary | Full results | Run configuration |
| --- | --- | --- | --- |
| `mistral-7b-instruct-v0.3` | [CSV](runs/tram_relation_mistral_full/analysis/condition_summary.csv) | [Analysis files](runs/tram_relation_mistral_full/analysis/) | [Mistral example](configs/mistral.example.json) |
| `qwen/qwen3-4b-2507` | [CSV](runs/tram_relation_qwen3_4b_full/analysis/condition_summary.csv) | [Analysis files](runs/tram_relation_qwen3_4b_full/analysis/) | [Qwen example](configs/qwen3_4b.example.json) |
| `ibm/granite-3.2-8b` | [CSV](runs/tram_relation_granite_full/analysis/condition_summary.csv) | [Analysis files](runs/tram_relation_granite_full/analysis/) | [Granite example](configs/granite.example.json) |

| Condition | Prompt | Options |
| --- | --- | --- |
| `F-O` | Full question and context | Original |
| `F-R` | Full question and context | Repaired |
| `C-O` | Options alone | Original |
| `C-R` | Options alone | Repaired |

The repair canonicalizes temporal-relation labels and replaces duplicate distractors while preserving the silver answer position. Canonical accuracy uses the original silver keys and counts unreadable responses as incorrect. Each run used one request in flight during evaluation.

<details>
<summary>Files in each analysis directory</summary>

| File | Contents |
| --- | --- |
| `condition_summary.csv` | Accuracy, invalid-response rate, strict format, F1, HTTP latency and token coverage |
| `final_scores.json` | Score report, provenance hashes and analysis assumptions |
| `primary_tests.csv` | F-R minus F-O and F-R minus C-R with exact McNemar tests, paired bootstrap intervals and Holm adjustment |
| `punctuation_sensitivity_tests.csv` | The same comparisons under the punctuation sensitivity rule |
| `repair_strata.csv` | Descriptive results by repair stratum |
| `technical_latency_serial.csv` | Serial calibration timings |
| `predictions.csv` | One row per evaluation request with parsed predictions, silver labels and request IDs |

</details>

The original scorer uses a fixed Holm family size of eight for each independent run and pads unused slots with p = 1. Use the log10 p-value columns when the floating-point p-value is zero. The census describes the pinned snapshot. Paired uncertainty estimates assume independent question pairs because the source has no document IDs for clustering.

## Verify the files

From the repository root, run the verifier with Python 3.12 or later. It checks the SHA-256 of every file listed in the [bundle manifest](PUBLIC_SHA256_MANIFEST.json). You can verify and inspect the result tables without downloading the benchmark or loading a model.

```sh
python -B verify_public_bundle.py
```

## Reproduce a run

### 1. Get the pinned input

Download the official archive to `input/relation.zip` and leave it zipped. The schedule builder checks its SHA-256 and uses the bundled `input/previous_splits.json` to select 40 technical items. [Pinned archive](https://github.com/EternityYW/TRAM-Benchmark/blob/cca694f091316bf5e6eabdd47a3d77b637d57713/datasets/relation.zip)

```sh
curl -fL https://raw.githubusercontent.com/EternityYW/TRAM-Benchmark/cca694f091316bf5e6eabdd47a3d77b637d57713/datasets/relation.zip -o input/relation.zip
python -B local/scripts/full_inputs.py
```

On Windows, use `curl.exe` if `curl` resolves to a PowerShell alias. The expected archive SHA-256 is `62a6f39e1f3aab3f55086a11fd611184676b7a36d8494f48a4c715c600536dc7`. The offline check validates 102,457 MCQ/SAQ pairs and confirms 409,828 unique evaluation requests and 160 unique technical requests.

### 2. Start LM Studio

The runner and scorer use the Python standard library. Load the matching GGUF checkpoint in LM Studio and start the OpenAI-compatible server at `http://127.0.0.1:1234/v1`. If authentication is enabled, set `LM_STUDIO_API_TOKEN` in your shell. [Python downloads](https://www.python.org/downloads/) · [LM Studio API setup](https://lmstudio.ai/docs/developer/openai-compat)

The reference runs used LM Studio 0.4.23, the `llama.cpp-win-x86_64-nvidia-cuda12-avx2@2.33.0` runtime, and Q4_K_M GGUF weights with their native chat templates. The example configurations include checkpoint sizes and available weights hashes. Qwen is identified by its indexed variant and file size. Fill in the environment fields for your setup.

### 3. Run the technical checks and evaluation

Pass a model configuration explicitly. The Granite example below writes under `reproduction/granite/`. Use the model links above for the other configurations.

```sh
python -B run_experiment.py --config configs/granite.example.json --list-models
python -B run_experiment.py --config configs/granite.example.json --technical-only
python -B run_experiment.py --config configs/granite.example.json
```

The optional `--probe-only` mode sends four preflight requests and writes under a separate `_probe` directory. The technical stage calibrates concurrency and writes a review. For a flagged run, review the responses before using `--accept-technical MODEL --review-note "reason"` with the full-run command. To resume, use the same config and output directory. For a changed configuration, select a fresh output directory.

A full run writes `status.json`, `experiment.json`, a model directory with the SQLite ledger and execution records, and an `analysis/` directory with scores and predictions. Keep the ledger and frozen metadata together if you want to invoke the scorer separately.

```sh
python -B local/scripts/score_local.py --runs reproduction/granite/model_c40c834c0bc4 --output reproduction/granite/rescore/final_scores.json
```

### Validation performed

Preparation checks on Python 3.12.14 validated the pinned input, schedule counts, CLI help and three configuration schemas. A loopback mock verified model listing and four preflight requests. The resume test covered an HTTP 503, retry, duplicate prevention, retention of invalid answers and gzip export. These checks used no model weights and did not re-score the archived results.

## License and data

The runner, scorer and supporting Python scripts are available under the [MIT License](LICENSE). The benchmark inputs and run artifacts are outside the scope of this software license.

The benchmark archive is obtained directly from upstream. TRAM carries an [upstream MIT notice](input/LICENSE), and the Relation questions derive from TempEval-3 corpora with their own terms. [TRAM data sources](https://github.com/EternityYW/TRAM-Benchmark/blob/cca694f091316bf5e6eabdd47a3d77b637d57713/data_sources.txt) · [TempEval-3 paper](https://aclanthology.org/S13-2001/)

When citing the benchmark, use Wang and Zhao (2024), *TRAM: Benchmarking Temporal Reasoning for Large Language Models*, Findings of ACL. [Paper and citation](https://aclanthology.org/2024.findings-acl.382/)
