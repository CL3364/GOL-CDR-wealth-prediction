# GOL CDR Wealth Prediction

**UC Berkeley Global Opportunity Lab — URAP Feature Engineering Research**

Feature engineering research for predicting household wealth from mobile phone data (Call Detail Records). Features are evaluated against real 2018 Togo CDR data on a Google Cloud Run leaderboard.

> **Best result:** Featurizer 3 ranked **#1 of 10 researchers**, advancing CIDER's R² from **0.19 → 0.23** on real Togo CDR data.

---

## Background

The [Global Opportunity Lab](https://gol.berkeley.edu) develops algorithms to identify the poorest households in low-income countries, so that partners (World Food Programme, GiveDirectly, World Bank) can direct cash transfers to those most in need. This repository contains feature engineering work for [CIDER](https://global-policy-lab.github.io/cider-documentation/intro.html), an open-source toolkit that converts raw mobile phone network data into machine learning features.

The core task: given raw CDR (Call Detail Records) and mobile money transaction logs, engineer features that predict household consumption/wealth.

---

## Leaderboard Results

| Submission | Name | Key Approach | Real-Data R² |
|---|---|---|---|
| `featurizer_submission_3` | `usage_features` | Multi-source behavioral (CDR + MM + mobile data) | **0.23** ← #1 |
| `featurizer_submission_2` | `mm_convolution` | Mobile money recency convolution | — |
| `featurizer_submission_1` | `n_significant_places` | Mobility geography | — |

*R² measured via nested cross-validation (3-fold outer × 3-fold inner GridSearchCV) with Lasso and Random Forest against real 2018 Togo CDR consumption labels.*

---

## Repository Structure

```
GOL-CDR-wealth-prediction/
│
├── README.md
├── LICENSE
├── requirements.txt
│
├── submission_quickstart.ipynb       # Submit a Featurizer to the eval server
│
├── featurizer_submission_1.py        # v1: Mobility — n_significant_places
├── featurizer_submission_2.py        # v2: Mobile money convolution features
├── featurizer_submission_3.py        # v3: Multi-source behavioral [BEST — #1]
├── featurizer_submission_3.1.py      # v3 variant
├── featurizer_submission_3.2.py      # v3 variant
├── featurizer_submission_3.3.py      # v3 variant
├── featurizer_submission_3.4.py      # v3 variant
├── featurizer_submission_3.5.py      # v3 variant
├── featurizer_submission_4.py        # v4: Spectral graph embeddings + MM
├── featurizer_submission_4.1.py      # v4 variant
├── featurizer_submission_4.2.py      # v4 variant
├── featurizer_submission_4.3.py      # v4 variant
├── featurizer_submission_4.4.py      # v4 variant
├── featurizer_submission_5.py        # v5: Graph Convolutional Network (GCN)
│
├── CDR\ (n_significant_places).ipynb # Notebook: mobility feature exploration
├── CDR\ mm_convolusion.ipynb         # Notebook: mobile money convolution + ML eval
├── CDR\ usage.ipynb                  # Notebook: CDR behavioral feature exploration
├── CDR\ test.ipynb                   # Notebook: scratch/testing
└── CDR\ GCN.ipynb                    # Notebook: GCN implementation + training
```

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

### v1 — `n_significant_places` ([featurizer_submission_1.py](featurizer_submission_1.py))
**Approach:** Counts the number of distinct ~1.1 km grid cells a user placed calls from, as a proxy for geographic mobility.

**Key idea:** Wealthier users (traders, professionals) visit more locations; subsistence farmers stay local. Latitude/longitude are rounded to 2 decimal places (~1.1 km grid) to suppress noise from adjacent antennas.

**Features:** `n_significant_places`

---

### v2 — Mobile Money Convolution ([featurizer_submission_2.py](featurizer_submission_2.py))
**Approach:** Applies 1D convolution with exponential decay kernels over daily mobile money activity to produce recency-weighted features.

**Key idea:** Recent transactions carry more signal than old ones. An exponential kernel (`τ=30`) weights the last 30 days heavily before computing trend, burstiness, and peak statistics.

**Features:** `mm_log_total`, `mm_trend`, `mm_burstiness`, `mm_peak_ratio`, `mm_log_n_txn_days`, `mm_log_avg_amount`, `mm_log_n_txn`, `has_mobile_money`

---

### v3 — Multi-Source Behavioral Features ([featurizer_submission_3.py](featurizer_submission_3.py)) ★ #1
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

### v4 — Spectral Graph Embeddings ([featurizer_submission_4.py](featurizer_submission_4.py))
**Approach:** Computes the top-k Laplacian eigenvectors of the CDR call graph as node embeddings, combined with mobile money convolution features.

**Key idea:** Spectral embeddings capture community structure and 2-hop+ neighborhood information that per-node features miss. Users embedded near wealthier neighbors inherit some of that signal via homophily.

**Features:** `spec_0` … `spec_15` (k=16 eigenvectors) + mobile money features

---

### v5 — Graph Convolutional Network ([featurizer_submission_5.py](featurizer_submission_5.py))
**Approach:** Implements a 2-layer GCN (Kipf & Welling, ICLR 2017) from scratch using NumPy/SciPy, trained semi-supervised on a proxy target (`log_mobiledata_days`, r=0.634 with consumption).

**Key idea:** Consumption labels are unavailable at featurize time, so the GCN is trained to predict mobile data usage as a proxy. The graph structure propagates signal to unlabeled nodes via homophily. No PyTorch dependency — pure NumPy/SciPy for eval server compatibility.

**Architecture:** Input (10 features) → GCNLayer(10→5, tanh) → LinearOutputLayer(5→1)

**Features:** `gcn_pred`, `gcn_in_graph`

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
