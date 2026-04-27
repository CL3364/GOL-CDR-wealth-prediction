# GOL CDR Wealth Prediction

**UC Berkeley Global Opportunity Lab — URAP Feature Engineering Research**

Feature engineering research for predicting household wealth from mobile phone data (Call Detail Records). Features are evaluated against real 2018 Togo CDR data on a Google Cloud Run leaderboard.

> **Best result:** Featurizer 3 ranked **#1 of 10 researchers**, advancing CIDER's R² from **0.19 → 0.23** on real Togo CDR data. The v6 GCN lifts holdout R² to **0.31** when merged with CIDER baseline features.

---

## ⭐ How to Read This Repository

> **The submission file you want is the one without a decimal in its name.**
>
> Inside each `src/featurizers/<version>/` folder, the file named **`featurizer_submission_<N>.py`** (no decimal — e.g., `featurizer_submission_3.py`, `featurizer_submission_6.py`, `featurizer_submission_7.py`) is the **completed, headline submission** for that version. It is the best-performing, most-polished version of that approach and the one that was actually submitted to the eval server.
>
> Files with decimals — `featurizer_submission_3.1.py`, `3.2.py`, `7.1.py` … `7.52.py`, etc. — are intermediate variants, ablations, and per-feature isolation studies kept for transparency and reproducibility. **They are not the final submissions.**
>
> If you are reviewing this project, **navigate directly to the no-decimal files**:
>
> | Version | Read this file |
> |---|---|
> | v1 — Mobility | [`src/featurizers/v1_mobility/featurizer_submission_1.py`](src/featurizers/v1_mobility/featurizer_submission_1.py) |
> | v2 — Mobile-money convolution | [`src/featurizers/v2_mm_convolution/featurizer_submission_2.py`](src/featurizers/v2_mm_convolution/featurizer_submission_2.py) |
> | v3 — Multi-source behavioral ★ | [`src/featurizers/v3_multisource/featurizer_submission_3.py`](src/featurizers/v3_multisource/featurizer_submission_3.py) |
> | v4 — Spectral graph embeddings | [`src/featurizers/v4_spectral/featurizer_submission_4.py`](src/featurizers/v4_spectral/featurizer_submission_4.py) |
> | v5 — 1-layer GCN (draft) | [`src/featurizers/v5_gcn_draft/featurizer_submission_5.py`](src/featurizers/v5_gcn_draft/featurizer_submission_5.py) |
> | v6 — 2-layer GCN | [`src/featurizers/v6_gcn/featurizer_submission_6.py`](src/featurizers/v6_gcn/featurizer_submission_6.py) |
> | v7 — Graph algorithms catalogue | [`src/featurizers/v7_algorithms/featurizer_submission_7.py`](src/featurizers/v7_algorithms/featurizer_submission_7.py) |

---

## Background

The [Global Opportunity Lab](https://gol.berkeley.edu) develops algorithms to identify the poorest households in low-income countries, so partners (World Food Programme, GiveDirectly, World Bank) can direct cash transfers to those most in need. This repository contains feature engineering work for [CIDER](https://global-policy-lab.github.io/cider-documentation/intro.html), an open-source toolkit that converts raw mobile phone network data into machine learning features.

The core task: given raw CDR (Call Detail Records) and mobile money transaction logs, engineer features that predict household consumption/wealth.

---

## Leaderboard Results

| Submission | Name | Key Approach | Real-Data R² |
|---|---|---|---|
| [`v3_multisource/featurizer_submission_3.py`](src/featurizers/v3_multisource/featurizer_submission_3.py) | `usage_features` | Multi-source behavioral (CDR + MM + mobile data) | **0.23** ← #1 |
| [`v6_gcn/featurizer_submission_6.py`](src/featurizers/v6_gcn/featurizer_submission_6.py) | 2-layer GCN | 2-hop graph embedding + JK-Net output | **0.31** (merged) |
| [`v7_algorithms/featurizer_submission_7.py`](src/featurizers/v7_algorithms/featurizer_submission_7.py) | `graph_algorithms` | 52-algorithm graph-feature catalogue (centrality, community, embeddings, mobility) | — |
| [`v2_mm_convolution/featurizer_submission_2.py`](src/featurizers/v2_mm_convolution/featurizer_submission_2.py) | `mm_convolution` | Mobile money recency convolution | — |
| [`v1_mobility/featurizer_submission_1.py`](src/featurizers/v1_mobility/featurizer_submission_1.py) | `n_significant_places` | Mobility geography | — |

*R² measured via nested cross-validation (3-fold outer × 3-fold inner GridSearchCV) with Lasso and Random Forest against real 2018 Togo CDR consumption labels.*

---

## Repository Structure

```
GOL-CDR-wealth-prediction/
│
├── README.md
├── LICENSE
├── requirements.txt
├── submission_quickstart.ipynb          # POST a featurizer to the eval server
│
├── src/
│   └── featurizers/
│       ├── v1_mobility/                 # n_significant_places
│       ├── v2_mm_convolution/           # recency-weighted mobile money
│       ├── v3_multisource/              # CDR + MM + mobile data behavioral ★ #1
│       ├── v4_spectral/                 # Laplacian eigenvector embeddings + MM
│       ├── v5_gcn_draft/                # 1-layer GCN (NumPy/SciPy, from scratch) — draft
│       ├── v6_gcn/                      # 2-layer GCN, JK-Net multi-scale output
│       └── v7_algorithms/               # 52-algorithm graph-feature catalogue (1 headline + 52 per-feature ablations)
│
├── notebooks/
│   ├── mobility_features.ipynb          # v1 exploration
│   ├── mm_convolution.ipynb             # v2 convolution + ML eval pipeline
│   ├── usage_features.ipynb             # v3 behavioral feature exploration
│   ├── gcn.ipynb                        # v5/v6 GCN implementation + training
│   ├── scratch.ipynb                    # testing / sandbox
│   └── gnn_tsne.png                     # t-SNE of GCN embeddings
│
└── references/                           # cited papers (PDF)
    ├── Kingma_et_al_2015_Adam.pdf
    ├── Kipf_et_al_2017_GCN.pdf
    ├── Wang_et_al_2026_Lions_and_Muons.pdf
    └── Xu_et_al_2019_How_Powerful_are_GNNs.pdf
```

Each `src/featurizers/<version>/` folder contains the headline submission (the **no-decimal** file — `featurizer_submission_<N>.py`) plus experimental variants explored during that iteration. For example, `featurizer_submission_3.py` is the #1 submission and `3.1`–`3.5` are ablations; `featurizer_submission_7.py` is the curated multi-feature submission and `7.1`–`7.52` isolate one graph algorithm each. **Read the no-decimal file first.**

> **Data directories (`togo/`, `malawi/`) are excluded** from this repository. Raw CDR data is proprietary and managed separately.

---

## Featurizer Interface

Every submission follows the same interface:

```python
class Featurizer:

    def name(self) -> str:
        """Short identifier shown on the leaderboard."""
        return 'my_featurizer'

    def featurize(self, cdr, mobile_money, mobile_data,
                  recharges, antennas, shapefiles) -> pd.DataFrame:
        """
        All inputs are pandas DataFrames (or None).
        Returns a DataFrame indexed by phone_number.
        """
        ...
```

All inputs are pandas DataFrames matching the column schemas in the `togo/` and `malawi/` data directories. `recharges` is currently `None` for Togo data.

---

## Submission Progression

### v1 — `n_significant_places` ([src/featurizers/v1_mobility/featurizer_submission_1.py](src/featurizers/v1_mobility/featurizer_submission_1.py))
**Approach:** Counts the number of distinct ~1.1 km grid cells a user placed calls from, as a proxy for geographic mobility.

**Key idea:** Wealthier users (traders, professionals) visit more locations; subsistence farmers stay local. Latitude/longitude are rounded to 2 decimal places (~1.1 km grid) to suppress noise from adjacent antennas.

**Features:** `n_significant_places`

---

### v2 — Mobile Money Convolution ([src/featurizers/v2_mm_convolution/featurizer_submission_2.py](src/featurizers/v2_mm_convolution/featurizer_submission_2.py))
**Approach:** Applies 1D convolution with exponential decay kernels over daily mobile money activity to produce recency-weighted features.

**Key idea:** Recent transactions carry more signal than old ones. An exponential kernel (`τ=30`) weights the last 30 days heavily before computing trend, burstiness, and peak statistics.

**Features:** `mm_log_total`, `mm_trend`, `mm_burstiness`, `mm_peak_ratio`, `mm_log_n_txn_days`, `mm_log_avg_amount`, `mm_log_n_txn`, `has_mobile_money`

---

### v3 — Multi-Source Behavioral Features ([src/featurizers/v3_multisource/featurizer_submission_3.py](src/featurizers/v3_multisource/featurizer_submission_3.py)) ★ #1
**Approach:** Combines 16 features across CDR behavioral signals, social network dynamics, mobile money, and mobile data usage.

**Key idea:** No single data source alone predicts wealth well. Combining CDR activity patterns, social contact retention, mobile money inclusion, and data usage creates a richer behavioral fingerprint.

**Feature groups:**
| Group | Features | Count |
|---|---|---|
| CDR behavioral | `cdr_log_n_calls`, `cdr_active_day_fraction`, `cdr_log_n_unique_contacts`, `max_gap_normalized`, `cdr_log_total_duration`, `cdr_log_mean_call_duration`, `cdr_call_fraction`, `cdr_burstiness`, `has_intl_calls` | 9 |
| Social | `regular_contact_loss` (H1→H2 regular contact churn) | 1 |
| Mobile money | `has_mobile_money`, `mm_log_avg_amount`, `mm_large_payment_ratio`, `mm_log_n_txn` | 4 |
| Mobile data | `log_mdata_volume`, `mdata_burstiness` | 2 |

**Notable feature — `regular_contact_loss`:** Fraction of strong ties (contacts called ≥2× in the first half of the observation window) that disappear in the second half. Social disruption is a direct signal of economic shock.

---

### v4 — Spectral Graph Embeddings ([src/featurizers/v4_spectral/featurizer_submission_4.py](src/featurizers/v4_spectral/featurizer_submission_4.py))
**Approach:** Computes the top-k Laplacian eigenvectors of the CDR call graph as node embeddings, combined with mobile money convolution features.

**Key idea:** Spectral embeddings capture community structure and 2-hop+ neighborhood information that per-node features miss. Users embedded near wealthier neighbors inherit some of that signal via homophily.

**Features:** `spec_0` … `spec_15` (k=16 eigenvectors) + mobile money features

---

### v5 — Graph Convolutional Network (1-layer, draft) ([src/featurizers/v5_gcn_draft/featurizer_submission_5.py](src/featurizers/v5_gcn_draft/featurizer_submission_5.py))
**Approach:** Implements a 1-layer GCN (Kipf & Welling, ICLR 2017) from scratch using NumPy/SciPy, trained semi-supervised on a proxy target (`log_mobiledata_days`, r=0.634 with consumption).

**Key idea:** Consumption labels are unavailable at featurize time, so the GCN is trained to predict mobile data usage as a proxy. The graph structure propagates signal to unlabeled nodes via homophily. No PyTorch dependency — pure NumPy/SciPy for eval-server compatibility.

**Architecture:** Input (10 features) → GCNLayer(10→5, tanh) → LinearOutputLayer(5→1)

**Features:** `gcn_pred`, `gcn_in_graph`

---

### v6 — Graph Convolutional Network (2-layer, multi-scale) ([src/featurizers/v6_gcn/featurizer_submission_6.py](src/featurizers/v6_gcn/featurizer_submission_6.py))
**Approach:** Extends v5 to a 2-layer GCN capturing 2-hop neighborhoods, with JK-Net style (Xu et al., ICML 2018) multi-scale output — emitting 1-hop embeddings, 2-hop embeddings, and a scalar prediction simultaneously.

**Key idea:** With 3 months of CDR data the graph is dense enough that 2-hop aggregation captures "friends-of-friends" wealth clustering that per-node and 1-hop features fundamentally cannot encode. Concatenating 1-hop and 2-hop representations lets downstream models (Lasso for the scalar, RF/LightGBM for the embeddings) select the most useful neighborhood scale.

**Architecture:** Input (13 features) → GCN(13→16, tanh) → GCN(16→16, tanh) → LinearOut(16→1)

**Outputs (34 features):** `gcn_h1_0..15`, `gcn_h2_0..15`, `gcn_pred`, `gcn_in_graph`

**Performance (merged with CIDER baseline):** Holdout R² = **0.308** (95% CI 0.289–0.334), Pearson 0.565, Spearman 0.554.

---

### v7 — Graph Algorithms Catalogue ([src/featurizers/v7_algorithms/featurizer_submission_7.py](src/featurizers/v7_algorithms/featurizer_submission_7.py))
**Approach:** A consolidated featurizer that runs 52 graph/network algorithms (centrality, community detection, embeddings, temporal motifs, mobility, geographic priors) over the CDR call graph, mobile-money graph, and antenna graph, producing a wide per-user feature matrix indexed by `phone_number`.

**Key idea:** Rather than picking one graph signal, instrument every well-known node-level graph statistic from the literature (PageRank, k-core, Burt structural holes, GCN-style embeddings, burstiness, radius of gyration, etc.) so a downstream learner can pick the few that survive feature selection on real data. The 52 isolation files (`featurizer_submission_7.1.py` … `7.52.py`) score each algorithm in isolation against the eval server.

**Implementation notes:** Pure NumPy / SciPy / scikit-learn (no NetworkX), with O(N²)/O(N³) blocks gated by graph size and graceful zero-fall-back so a single failure does not crash the whole featurizer.

---

## How to Submit

Requires a `@berkeley.edu` Google account with access to the eval project:

```bash
# 1. Authenticate
gcloud auth login
gcloud config set project gol-cdr-featurization-comp

# 2. Open submission notebook and run all cells
jupyter notebook submission_quickstart.ipynb
```

Results are emailed from `featurizationtestserver@gmail.com` and logged to the leaderboard Google Sheet.

---

## Key Data Facts

- ~618 CDR users in Togo synthetic data; only ~33% appear in mobile money records
- Mobile money transactions are ~99% Cashouts to ~48 agent IDs
- Typical users have 2–5 transactions over ~90 days
- Baseline (CIDER synthetic-only) Random Forest R² ≈ 0.935 on synthetic; ~0.19 on real data

---

## Author

**Caleb Lee** — Undergraduate Researcher, Machine Learning & Feature Engineering
UC Berkeley Global Opportunity Lab

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
