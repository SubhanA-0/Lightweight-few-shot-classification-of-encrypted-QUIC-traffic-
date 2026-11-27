# Lightweight Few-Shot Classification of Encrypted QUIC Traffic

A leakage-resistant study of depthwise-separable encoders for recognising **new encrypted QUIC service classes from only a handful of labelled flows**, evaluated on CESNET-QUIC22.

Course project, Computer Networks, FAST-NUCES Islamabad.

**Authors:** Subhan Ahmed (24I-2613), Sohaib Hayat Rana (24I-0010)

**Links:** [Paper (PDF)](paper/Phase4_Research_Paper.pdf) | [Presentation video](VIDEO_LINK_HERE) | [Dataset](https://zenodo.org/record/7963302)

---

## Overview

Most encrypted-traffic classifiers are closed-set: every new service needs a large labelled set and retraining. This project asks whether a small encoder (66,240 parameters) can adapt to **31 unseen service classes** from 1, 5 or 10 labelled flows, under a strict evaluation with flow-level splits, duplicate removal, training-only scaling, and queries drawn from the week after the support flows.

**Method.** A depthwise-separable 1D-CNN takes the first 30 packets of a flow (inter-packet time, direction, payload size) plus 11 flow statistics and produces a 128-d L2-normalised embedding. It is pre-trained on 70 base classes with supervised contrastive (SupCon) loss, then frozen. Novel classes are recognised with prototypes (prototypical network) or a linear probe fitted on the support embeddings.

**Baselines.** Random Forest on flow statistics, a standard-convolution CNN, the same encoder trained with cross-entropy (with prototypes and with a linear probe), and SupCon with a linear probe.

## Key results

Macro F1 on next-week queries, mean over three training seeds (Random Forest: ten episode seeds).

| Model | 5-way 1-shot | 5-way 5-shot | 5-way 10-shot |
|---|---|---|---|
| Proposed: DS-CNN + SupCon + ProtoNet | 0.652 | 0.762 | 0.816 |
| DS-CNN + CE + ProtoNet | 0.682 | 0.786 | 0.830 |
| DS-CNN + CE + linear probe | 0.680 | **0.802** | **0.844** |
| Std. CNN + CE + ProtoNet | **0.692** | 0.791 | 0.832 |
| Random Forest (flow statistics) | 0.290 | 0.459 | 0.548 |

In the full 31-way task at 5 shots the proposed model reaches 0.457 against 0.239 for the Random Forest.

Main findings:
- Learned sequence embeddings are far better than flow statistics.
- **SupCon pre-training did not help** in this setup (not tuned). Cross-entropy was 0.014 to 0.030 higher in 5-way macro F1, and a linear probe was best at 5 and 10 shots.
- Depthwise-separable layers use 44% fewer parameters and 2.7x fewer MACs (353,312 vs 942,880) than standard convolutions for at most 0.010 macro F1.
- Packet size is the most informative input (removal costs 0.053 F1), then timing (0.035), then direction (0.020). The 11 flow statistics add nothing measurable.
- A one-week time shift lowers macro F1 by at most 0.021.

Limitations: one dataset, one class split (seed 42), single-run ablations, one-week gap. See the paper for details.

## Dataset

**CESNET-QUIC22**, a one-month QUIC dataset (153M flows, 31 Oct to 27 Nov 2022) captured on the CESNET2 backbone, with packet sequences and service labels.

- Zenodo (used via DataZoo): https://zenodo.org/record/7963302
- Zenodo (original release, DOI 10.5281/zenodo.7409923): https://zenodo.org/record/7409923
- Data article: https://doi.org/10.1016/j.dib.2023.108888
- Loader library, `cesnet-datazoo`: https://github.com/CESNET/cesnet-datazoo

This repository does not contain the dataset. The notebook loads it with `cesnet-datazoo` (XS size, all known services). Training week is `W-2022-44`, test week is `W-2022-45`.

## Repository structure

```
.
├── README.md
├── notebooks/
│   └── Phase3_Implimentation_and_experimentation.ipynb
├── paper/
│   ├── Phase4_Research_Paper.pdf
│   └── latex/                (main.tex, references.bib, figs/)
├── results/                  (res_all.csv, res_seeds.csv, res_prf.csv, efficiency.csv)
└── figures/
```

Adjust the tree to match what you actually upload.

## How to run

1. Open the notebook in Google Colab with a GPU runtime.
2. Install dependencies (the notebook does this in its first cell):
   ```
   pip install cesnet-datazoo torch scikit-learn pandas numpy matplotlib
   ```
3. Run all cells. The notebook downloads CESNET-QUIC22 (XS), builds the class split and leakage-safe subsets, trains the encoders, and runs the episode evaluation.

## Reproducibility

| Item | Setting |
|---|---|
| Dataset | CESNET-QUIC22, XS size, 101 service classes |
| Weeks | Train/support: W-2022-44. Queries: W-2022-45 |
| Class split | 70 base, 31 novel, seed 42 |
| Per-class caps | 4,000 (base train), 500 (base val, support pool), 300 (queries) |
| Input | First 30 packets (time, direction, size) + 11 flow statistics |
| Encoder | Depthwise-separable 1D-CNN, 66,240 parameters |
| Training | Adam, one-cycle, max LR 2e-3, batch 512, 20 epochs, SupCon tau = 0.1 |
| Few-shot | Prototypes, or logistic regression (C = 10) |
| Seeds | Training 0, 1, 2 (ablations: 0). Episodes 0 to 9. Sampling 1 to 5 |
| Episodes | 10 per seed for 5-way, 3 per seed for 31-way, up to 50 queries per class |
| Hardware | Google Colab GPU runtime |

GPU model and exact library versions were not logged during the experiments. Add the output of `pip list` here if you re-run them.

## Citation

If you use the dataset, please cite:

```
Luxemburk, J., Hynek, K., Cejka, T., Lukacovic, A., Siska, P.
CESNET-QUIC22: A large one-month QUIC network traffic dataset from backbone lines.
Data in Brief 46, 108888 (2023). https://doi.org/10.1016/j.dib.2023.108888
```

## Acknowledgements and AI-tool usage

The manuscript text was drafted with the help of a large language model (Claude, Anthropic). The experiments, code and results are the authors' own.
