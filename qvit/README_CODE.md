# QViT — Technical Code & Reproducibility Guide

This document provides the complete technical reference for reproducing every experiment, statistical test, table, and figure in the manuscript:

> *"QViT: Distillation and Dynamic Quantization of Compact Vision Transformers for On-Device Tomato Leaf Disease Diagnosis under Leakage-Free Evaluation"* (*Expert Systems with Applications*)

For manuscript metadata, abstract, data availability, and citation details, see [`README.md`](README.md).

## Contents

| Path | Description |
|---|---|
| `qvit/run_all.py` | Single entry point: data preparation and leakage audit, training of teachers, students, and baselines (CE / KD), PTDQ INT8 quantization, evaluation, and benchmarking. Every job is resumable and writes its config, learning curve (`log.csv`), per-image logits (`preds_val_fp32.npz`, `preds_test_fp32.npz`, `preds_test_int8.npz`), and `metrics.json`. |
| `qvit/qvit/` | Core library: `data.py` (caching, dihedral pHash, capture-time burst/session grouping, group-disjoint splits, leakage audit), `models.py` (DeiT students, CNN teachers, compact baselines, from-scratch ViTs S1–S3), `train.py` (CE / DeiT-KD training, AMP, early stopping, evaluation), `quant.py` (dynamic INT8 quantization and precision/sensitivity evaluation), `bench.py` (size, MACs, CPU/GPU latency, throughput, peak RAM, GPU energy via NVML), `metrics.py`, `npml.py` (exact NumPy ML/statistics utilities replacing SciPy/scikit-learn), `augment.py`, `weights.py`, `estimate.py`, `extras.py`, `common.py`. |
| `qvit/tools/colab_summary.py` | Summarizes a multi-seed GPU work directory into `colab_summary.json`: per-configuration metrics, paired exact McNemar tests, bootstrap confidence intervals, INT8 effects, benchmarks, and leakage audit. |
| `qvit/tools/make_paper_numbers.py` | Generates every manuscript number (`results_macros.tex`, used as `\res{key}`) and every results table (`tables/*.tex`) from `colab_summary.json` and the per-image predictions of the CPU runs. |
| `qvit/tools/make_paper_figures.py` | Generates the manuscript result figures (Figs. 5–8). |
| `qvit/tools/make_clean_tex.py` | Produces clean manuscript `.tex` source from the highlighted version. |
| `qvit/audit_original.py`, `audit_extra/` | Near-duplicate audit of the original/legacy partitions (Table 2, Fig. 4), architecture parameter counts, INT8 sizes, and prediction file accuracies. |
| `QViT_Colab.ipynb` | Google Colab notebook used for the multi-seed GPU run. |
| `splits/` | Fixed group-disjoint split CSVs (`image path, class, group id, partition`): `tw.csv`, `zp_f0.csv`, `zp_f1.csv`, `zp_f2.csv`, `zp_orig.csv`, `zp_sess_f0.csv`, `zp_sess_f1.csv`. |
| `results_summary/colab_summary.json` | Aggregated summary of the reference GPU run (input to `make_paper_numbers.py` and `make_paper_figures.py`). |
| `manuscript_figure_sources/` | TikZ sources for Figs. 2 and 3. |

Legacy files retained for completeness: `qvit/analysis.py` (earlier-round analysis script), `qvit/tools/make_paper_numbers_round3.py`, and `qvit/tools/make_mock_results.py` (synthetic results for pipeline testing).

## Environment & Installation

### Dependencies and Tested Versions

- **Python:** `3.10`–`3.13`
- **Required packages:** `torch >= 2.4` with `torchvision`, `timm >= 0.9.12`, `numpy`, `Pillow` (see `qvit/requirements.txt`).
- **No SciPy / scikit-learn required:** Exact NumPy re-implementations are provided in `qvit/qvit/npml.py`.
- **Optional packages:** `psutil` (peak RAM profiling), `onnx` / `onnxruntime` (ONNX comparison), `matplotlib` (figure generation).
- **Exact environments used for manuscript results:**
  - **GPU run:** Python `3.13`, PyTorch `2.11` (CUDA `13.0`), `timm` `1.0.30`, NVIDIA L4, x86 quantized engine.
  - **CPU runs:** PyTorch `2.14` (CPU build), `timm` `1.0.30`, Windows 11, Intel Core Ultra (oneDNN quantized engine).

### Hardware and Device Selection

Designed to run unattended on one NVIDIA GPU (developed for an RTX 4090, 24 GB; manuscript GPU runs executed on an NVIDIA L4) under Windows or Linux. It also runs (more slowly) on CPU or Intel Arc / Core Ultra GPUs if a PyTorch XPU build is installed. Force a specific device with:

```bash
QVIT_DEVICE=cpu|cuda|xpu
```

### Manual Setup (Linux / macOS / Windows)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r qvit/requirements.txt
```


## Expected Data Layout (`--data_root`)

Datasets are not bundled (PlantVillage and Taiwan are public; ZPDD is archived on Zenodo, `DOI: 10.5281/zenodo.19767288`). Pass `--data_root` pointing to:

```text
<data_root>/
  PlantVillage/plantvillage dataset/color/Tomato___*        (and segmented/ for background tests)
  Taiwan tomato/.../Train/<class>  and  .../Test/<class>
  ZPDD/train|val|test/<class>
```


## Reproducibility Workflow

1. Execute the GPU protocol (`QViT_Colab.ipynb` / `--preset full`) and CPU presets (`--preset day`, `--preset ptday`).
2. Aggregate multi-seed GPU results (`tools/colab_summary.py`).
3. Generate LaTeX numbers, tables, and figures (`tools/make_paper_numbers.py`, `tools/make_paper_figures.py`).
4. *(Optional)* Audit legacy artifacts (`audit_original.py`) or run edge-device benchmarks (`--stages env arch bench`).

## How the Manuscript Results Were Produced

> **Note:** Commands invoking `run_all.py` assume you run from inside `qvit/` (`cd qvit`).

### 1. GPU Run — Main Results (Tables 3–7; Figs. 5, 7, 8; Three Seeds)

Executed via `QViT_Colab.ipynb`:

```bash
cd qvit
python run_all.py \
  --data_root <data_root> \
  --work <work_gpu> \
  --cache_dir /content/cache \
  --prune_ckpt \
  --datasets tw zp pv \
  --stages env prepare arch weights teachers pstudents baselines zp_orig bench pack
```

Default `--preset full` configuration:
- Teachers: 40 epochs
- Pretrained students and baselines: 50 epochs on Taiwan/ZPDD, 15 epochs on PlantVillage
- Batch size: 64
- Seeds: `42`, `123`, `2024`

*(Recovery provenance for the reference run: the ZPDD fold-2 VGG-19 teacher checkpoint was damaged by a Colab disconnection; its partial run folder was removed and `--stages teachers pstudents pack` was re-executed, retraining that teacher and the six students distilled from it.)*


### 3. General Tiered CLI Execution & Resuming

```bash
cd qvit
python run_all.py --data_root <data_root> --tier 1 --datasets tw zp pv
```

All runs are resumable: re-running after an interruption skips completed jobs automatically.


## Generating Manuscript Numbers, Tables, and Figures

From the repository root (if running from inside `qvit/`, pass `../results_summary/colab_summary.json`):

```bash
python qvit/tools/colab_summary.py <work_gpu> results_summary/colab_summary.json

python qvit/tools/make_paper_numbers.py \
  --colab results_summary/colab_summary.json \
  --runs <data_root>/qvit_work_day <data_root>/qvit_work_pt \
  --out <manuscript>/paper_results

python qvit/tools/make_paper_figures.py \
  --colab results_summary/colab_summary.json \
  --runs <data_root>/qvit_work_day <data_root>/qvit_work_pt \
  --out <manuscript>/paper_results
```

- Because `results_summary/colab_summary.json` is included in this archive, the last two commands reproduce all manuscript tables (`tables/*.tex`), LaTeX macros (`results_macros.tex`, referenced as `\res{key}`), and Figs. 5, 7, and 8 without the full GPU work folder.
- Fig. 6 and the CPU-run numbers additionally require the CPU work folders (`qvit_work_day` and `qvit_work_pt`) containing per-image predictions and learning curves.
- TikZ sources for Figs. 2 and 3 live in `manuscript_figure_sources/`, and `qvit/tools/make_clean_tex.py` builds the clean manuscript `.tex` from the highlighted source.

## Experiment Stages Reference

### Core Manuscript Protocol Stages

| Stage | Content |
|---|---|
| `env` | Environment, dependency, and compute-device verification. |
| `prepare` | Decode/cache images; dihedral-invariant perceptual hashing; ZPDD capture-time burst grouping (`30 s`) and capture sessions (`> 5 min` gaps); group-disjoint stratified splits (PlantVillage 80/10/10, Taiwan official test + group val, ZPDD 3-fold burst-group CV + 2-fold session-level sensitivity split); leakage report of original partitions. |
| `arch` | Automatic parameter counts/breakdown, FP32 and INT8 sizes, and INT8 vs. FP32 layer lists for all students and teachers. |
| `weights` | Pretrained weight initialization and verification. |
| `teachers` | Fine-tune ResNet-101, AlexNet, and VGG-19 (ImageNet init, 40 epochs), evaluated in FP32 and INT8. |
| `pstudents` | ImageNet-pretrained `DeiT-Ti` and `DeiT-S` training (without distillation and with DeiT-KD from each CNN teacher; 50 epochs on Taiwan/ZPDD, 15 on PlantVillage in `full` preset), followed by PTDQ INT8 evaluation. |
| `core` | Original from-scratch protocol (`DistillableViT` students, AdamW `lr=1e-5`, `wd=1e-2`, cosine schedule, same augmentation, checkpoint on validation loss) re-run on leakage-free splits: CE from scratch and DeiT-KD from scratch from each of the 3 teachers for equal epochs. |
| `baselines` | Compact and ViT baselines (`MobileNetV3-L`, `EfficientNet-Lite0`, `ShuffleNetV2`, `MobileViT-XS`, `TinyViT-5M`, `DeiT-Ti`, `DeiT-S`, ImageNet-pretrained) plus `DeiT-S-distilled` (CE vs. KD), evaluated FP32 and PTDQ INT8. |
| `zp_orig` | Same models evaluated on the original ZPDD `train`/`val`/`test` folders as provided, to quantify leakage optimism. |
| `bench` | MACs, params, size, CPU latency (mean/median/p95, batch sizes 1 and 8, 1 and 4 threads), throughput, peak RAM (fresh process), GPU latency (FP32/FP16), and energy (NVML). |
| `pack` | Packages metrics, predictions, logs, and splits (no checkpoints) into `qvit_results.zip`. |

### Additional / Extended Stages in `run_all.py`

| Stage | Content |
|---|---|
| `select` | Teacher selection on validation macro-F1 only. |
| `controls` | Four equal-budget arms for S2 (`CE 2E`; `CE E -> CE E`; `CE E -> KD E`; `KD 2E`; Tier 3 includes S1 and S3). |
| `qakd` | Quantization-aware KD (W8A8 fake-quant branch distilled from the teacher). |
| `quant` | Dynamic INT8 batch-size dependence, per-layer sensitivity, activation outliers, and per-tensor vs. per-channel vs. FP16 vs. simulated W6/W4 analyses. |
| `kdvariants` (Tier 2) | Logit KD, hard-label DeiT, feature KD, and soft `T=4`. |
| `imbalance` (Tier 2) | ZPDD class-weighted loss / balanced sampling, with and without KD. |
| `grid` (Tier 2) | `T in {0.5..5}` × `alpha in {0.1..0.9}` validation sweep (Taiwan, ZPDD fold 0). |
| `onnx` (Tier 2) | ONNX Runtime FP32 / dynamic INT8 / static INT8 (QDQ) accuracy and latency. |
| `extras` (Tier 2) | PlantVillage ↔ Taiwan cross-dataset evaluation on harmonized classes; 10 field corruptions × 3 severities (FP32 vs. INT8); PlantVillage background substitution (`segmented/`); attention-rollout mass on leaf; teacher–student CKA; healthy / unseen-disease OOD detection; teacher soft-label entropy. |

## Additional Entrypoints

- **Audit of Original / Legacy Artifacts (Table 2, Fig. 4):**

  ```bash
  python qvit/audit_original.py --root <folder_with_original_code_checkpoints_predictions>
  ```

  Reports the architecture, parameter count, INT8 size, test-set size/accuracy of every original prediction file, and near-duplicate partition leakage (with supporting materials in `audit_extra/`).

- **Edge Device Benchmarking (Optional — Raspberry Pi 5 / Jetson Orin Nano):**

  Copy `qvit/` to the edge device, install CPU wheels of `torch` and `onnxruntime` (plus `timm`, `numpy`, `Pillow`), and run only the benchmark stage:

  ```bash
  cd qvit
  python run_all.py --data_root <data_root> --stages env arch bench --datasets tw
  ```

  This produces `results/bench_*.json`. Energy measurement requires an external USB power meter (record average power during the 100 timed iterations).

## Key Generated Artifacts

Every training/evaluation run stores:
- `config.json` — full configuration and hyperparameters
- `log.csv` — epoch-level training/validation learning curves
- `preds_val_fp32.npz`, `preds_test_fp32.npz`, `preds_test_int8.npz` — per-image logits (class head, distillation head, and their average)
- `metrics.json` — `n`, `n_correct`, accuracy, macro-F1, per-class P/R/F1, confusion matrix, OvR macro-AUC, ECE, NLL, Brier score, and model sizes

Run-level and manuscript outputs:
- `results/bench_*.json` — latency, throughput, peak RAM, MACs, and GPU energy reports
- `splits/*.csv` — fixed group-disjoint splits (`tw.csv`, `zp_f0.csv`–`zp_f2.csv`, `zp_orig.csv`, `zp_sess_f0.csv`–`zp_sess_f1.csv`)
- `<work>/qvit_results.zip` — portable archive of metrics, predictions, logs, and splits (no checkpoints)
- `results_summary/colab_summary.json` — aggregated GPU summary
- `<manuscript>/paper_results/results_macros.tex`, `tables/*.tex`, and Figs. 5–8

## Reproducibility Notes

- **Group-disjoint splits:** All dataset partitions written by `prepare` are group-disjoint. The Taiwan and ZPDD CSVs are stored in `splits/`; the PlantVillage split (`pv.csv`) is generated in `<work>/splits/pv.csv` by `prepare` (copy it into `splits/` if bundling all splits directly).
- **Dynamic INT8 protocol (PTDQ):** INT8 accuracy and storage numbers apply `torch.ao.quantization.quantize_dynamic` across all `nn.Linear` layers and evaluate on CPU with batch size `1`.
- **Hardware and backend sensitivity:** Runtime latencies and quantized numerical behavior can vary across hardware architectures and quantized backends (for example, x86 vs. oneDNN on CPU, and CUDA vs. Intel XPU vs. CPU).
- **Programmatic number extraction:** Every quantitative result in the manuscript is computed directly from saved per-image predictions (`preds_*.npz` / `metrics.json`) using paired statistical tests (exact McNemar test and bootstrap confidence intervals); no numbers are typed by hand.
- **Disk and version-control hygiene:** Large datasets, image caches, and model checkpoints (`--prune_ckpt`) are excluded from version control and `qvit_results.zip`.