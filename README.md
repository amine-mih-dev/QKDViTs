# QViT: Code Repository for Journal Reproducibility

This repository contains the complete, leakage-free implementation used for dataset auditing, model training, cross-architecture knowledge distillation (KD), post-training dynamic INT8 quantization (PTDQ), CPU/GPU benchmarking, and programmatic generation of manuscript tables and figures for our study on on-device tomato leaf disease diagnosis.

It is prepared as a code-availability and reproducibility companion for peer review in *Expert Systems with Applications* and public GitHub release. For step-by-step execution details, experiment stages, and manuscript artifact scripts, see [`README_code.md`](README_code.md).

## Manuscript Information

- **Manuscript title:** QViT: Distillation and Dynamic Quantization of Compact Vision Transformers for On-Device Tomato Leaf Disease Diagnosis under Leakage-Free Evaluation
- **Journal:** *Expert Systems with Applications*
- **Submission ID:** [insert manuscript ID]
- **Corresponding author:** [insert name and email]
- **Keywords:** Plant Disease Classification; Vision Transformers; Knowledge Distillation; Model Quantization; Tomato Leaf Disease; Data Leakage; Transfer Learning; Edge AI

## Abstract

> Compact image classifiers are needed to diagnose tomato leaf conditions on low-cost field devices. We study a two-stage compression pipeline under a leakage-free protocol: cross-architecture knowledge distillation (KD) from fine-tuned CNN teachers (ResNet-101, VGG-19 and AlexNet) into ImageNet-pretrained compact Vision Transformer students with a DeiT distillation token (`DeiT-Ti` and `DeiT-S`), followed by post-training dynamic INT8 quantization (PTDQ) of all linear layers. Before training, all datasets were audited for near-duplicate leakage with dihedral-invariant perceptual hashing and capture-time grouping. In our field dataset ZPDD (507 smartphone images in 4 classes), every validation and test image of the original random split had a burst-mate of the same class in the training set; on that split a ViT trained from scratch scored 86.8%, against 64.1% under group-disjoint cross-validation. On leakage-free partitions and over three seeds, the INT8 `DeiT-Ti` student fine-tuned without distillation reaches 77.7% accuracy on the Taiwan dataset, 90.2% on ZPDD and 99.8% on PlantVillage in 6.0 MiB. Distillation raised the mean accuracy of `DeiT-Ti` by +1.8 to +2.4 points on Taiwan and +0.1 to +1.6 points on ZPDD, and that of `DeiT-S` by at most +1.8 points, but these gains were smaller than the variation between seeds, were significant (exact McNemar test) in only 4 of 18 per-seed comparisons on Taiwan and 4 of 18 on ZPDD, were similar with the weak AlexNet teacher and with ResNet-101, and vanished on PlantVillage. Dynamic quantization changed the accuracy of the DeiT students and of `DeiT-Ti`, `DeiT-S` and `MobileViT-XS` by at most 2.4 percentage points while reducing the storage of the DeiT models by 72–73%, but it collapsed the accuracy of `TinyViT-5M`, reduced single-thread CPU latency by only 1.3–1.8× for `DeiT-Ti` on two CPUs, and did not reduce peak memory. The ViT students of the original design, trained from scratch, reached only 59.8% and 64.1%. All numbers are regenerated from saved per-image predictions with paired statistical tests.

## Code Availability Statement

All source code, fixed split definitions, and summary files required to reproduce the reported computational workflow, statistical tests, tables, and figures are provided in this repository.

To support manuscript review and long-term traceability, a tagged GitHub release and immutable archive identifier (for example, a Zenodo DOI) will be linked to the final accepted version.

## Repository Scope

- **Near-duplicate leakage audit & group-disjoint splits:** Image decoding/caching, dihedral-invariant perceptual hashing (pHash), ZPDD capture-time burst (`30 s`) and session (`> 5 min`) grouping, group-disjoint stratified splits, and leakage quantification on original partitions.
- **Two-stage compression pipeline (KD + PTDQ):** Fine-tuning CNN teachers (`ResNet-101`, `VGG-19`, `AlexNet`), cross-architecture DeiT-KD into ImageNet-pretrained `DeiT-Ti` and `DeiT-S` students, and post-training dynamic INT8 quantization (`torch.ao.quantization.quantize_dynamic`) across all `nn.Linear` layers.
- **From-scratch ViTs & compact baselines:** Comparisons against from-scratch `DistillableViT` students and compact baselines (`MobileNetV3-L`, `EfficientNet-Lite0`, `ShuffleNetV2`, `MobileViT-XS`, `TinyViT-5M`).
- **Hardware & edge benchmarking:** Parameter/MAC accounting, FP32/INT8 sizes, CPU latency (1 and 4 threads, batch sizes 1 and 8), peak RAM, GPU latency/energy (NVML), and optional edge-board benchmarking.
- **Programmatic manuscript reporting:** Paired exact McNemar tests, bootstrap confidence intervals, and automated generation of LaTeX macros, tables, and figures directly from saved per-image predictions.

## Repository Structure

```text
.
|-- qvit/                         # Experiment suite, models, trainers, quantizer, benchmarks, tools
|   |-- qvit/                              # Core Python modules (data, models, train, quant, bench, metrics, npml, ...)
|   |-- tools/                             # Summary aggregation and LaTeX table/figure generation scripts
|   |-- run_all.py                         # Single entry point for all experiment stages
|   |-- audit_original.py                  # Near-duplicate, parameter, INT8 size, and accuracy audit (Table 2, Fig. 4)
|   |-- analysis.py                        # Legacy analysis script (kept for completeness)
|   |-- requirements.txt                   # Python dependencies
|-- splits/                                # Fixed group-disjoint partition CSVs
|   |-- tw.csv                             # Taiwan official test + group-disjoint validation split
|   |-- zp_f0.csv                          # ZPDD 3-fold burst-group CV (fold 0)
|   |-- zp_f1.csv                          # ZPDD 3-fold burst-group CV (fold 1)
|   |-- zp_f2.csv                          # ZPDD 3-fold burst-group CV (fold 2)
|   |-- zp_orig.csv                        # ZPDD original train/val/test partitions
|   |-- zp_sess_f0.csv                     # ZPDD 2-fold session-level sensitivity split (fold 0)
|   `-- zp_sess_f1.csv                     # ZPDD 2-fold session-level sensitivity split (fold 1)
|-- results_summary/
|   `-- colab_summary.json                 # Aggregated multi-seed GPU summary (input to manuscript tables/figures)
|-- manuscript_figure_sources/             # TikZ sources for Figs. 2 and 3
|-- audit_extra/                           # Supporting near-duplicate audit artifacts (Table 2, Fig. 4)
|-- QViT_Colab.ipynb                       # Google Colab notebook for the multi-seed GPU protocol
|-- README.md                              # Repository overview (this file)
`-- README_code.md                         # Complete technical & reproducibility guide
```

## Data Availability and Layout

Raw dataset images are not included in this repository and must be obtained from their original sources subject to their respective licenses:

- **PlantVillage** and **Taiwan Tomato** datasets are publicly available from their original repositories.
- **ZPDD** (507 smartphone images in 4 classes) is archived on Zenodo (`DOI: 10.5281/zenodo.19767288`).

Expected directory layout under `--data_root`:

```text
<data_root>/
  PlantVillage/plantvillage dataset/color/Tomato___*        (and segmented/ for background tests)
  Taiwan tomato/Train/<class>  and  .../Test/<class>
  ZPDD/train|val|test/<class>
```

> Note: Fixed group-disjoint CSVs for Taiwan and ZPDD are stored in `splits/`. The PlantVillage split file (`pv.csv`) is generated deterministically in `<work>/splits/pv.csv` by the `prepare` stage (or can be copied into `splits/` if already generated).

## Quick Start

1. **Create a Python (`3.10`–`3.13`) environment and install dependencies:**

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install -r qvit/requirements.txt
   ```


2. **Run the experiment suite** (see [`README_code.md`](README_code.md) for GPU, CPU, Windows, and tiered options):

   ```bash
   cd qvit
   python run_all.py \
     --data_root <data_root> \
     --work <work_gpu> \
     --datasets tw zp pv \
     --stages env prepare arch weights teachers pstudents baselines zp_orig bench pack
   ```

3. **Regenerate manuscript tables and figures** from the included `results_summary/colab_summary.json` (plus CPU run folders for Fig. 6):

   ```bash
   python qvit/tools/make_paper_numbers.py \
     --colab results_summary/colab_summary.json \
     --runs <data_root>/qvit_work_day <data_root>/qvit_work_pt \
     --out <manuscript>/paper_results

   python qvit/tools/make_paper_figures.py \
     --colab results_summary/colab_summary.json \
     --runs <data_root>/qvit_work_day <data_root>/qvit_work_pt \
     --out <manuscript>/paper_results
   ```

For the complete module breakdown, exact GPU/CPU manuscript commands, experiment stage reference, legacy audit (`audit_original.py`), edge benchmarking, and artifact specifications, please read **[`README_code.md`](README_code.md)**.

## Suggested Versioning for Publication

Before submitting the final repository link, create:

1. A Git tag corresponding to the manuscript results.
2. A GitHub release for that tag.
3. An immutable archive record (for example, a Zenodo DOI) linked in the manuscript.

## Citation

If you use this code or split protocol, please cite the associated manuscript:

```bibtex
@article{qvit2026,
  title   = {QViT: Distillation and Dynamic Quantization of Compact Vision Transformers for On-Device Tomato Leaf Disease Diagnosis under Leakage-Free Evaluation},
  author  = {Ammar Chouchane, Mohammed El Amine Mihoubi, El Ouanas Belabbaci, Yassine Himeur, Ahmed Tibermacine, Abdelmalik Ouamane},
  journal = {Expert Systems with Applications},
  year    = {2026},
  doi     = {<insert doi>}
}
```

If a software citation is requested in addition to the article citation, cite the repository release tag/DOI used for review.

## Contact

- **Technical issues:** Open a GitHub issue in this repository.
- **Correspondence:** [insert corresponding author email]