"""
Mobile money (4):
  has_mobile_money       — binary financial inclusion flag
  mm_log_avg_amount      — mean(log1p(amount)); differs from log1p(mean)
  mm_large_payment_ratio — max_log/mean_log; nonlinear ratio unavailable from CIDER max/mean
  mm_log_n_txn           — log1p(number of mobile money transactions)
"""
import numpy as np
import pandas as pd


# =============================================================================
# CDR SPLIT
# =============================================================================

def build_cdr_split(cdr):
    """
    Parse Togo CDR datetime, split into first and second half at the midpoint.
    Returns (h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users).
    """
    df = cdr.copy()
    df['dt'] = pd.to_datetime(df['datetime'])
    min_dt = df['dt'].min()
    max_dt = df['dt'].max()
    mid_dt = min_dt + pd.Timedelta(days=(max_dt - min_dt).days // 2)

    all_dates = pd.date_range(min_dt.normalize(), max_dt.normalize(), freq='D')
    mid_date  = mid_dt.normalize()
    h1_dates  = all_dates[all_dates < mid_date]
    h2_dates  = all_dates[all_dates >= mid_date]

    h1 = df[df['dt'] < mid_dt].copy()
    h2 = df[df['dt'] >= mid_dt].copy()
    all_users = sorted(df['caller_msisdn'].unique())

    return h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users


# =============================================================================
# D. MOBILE MONEY FEATURES
# =============================================================================

def mm_features(mobile_money, all_users):
    """
    4 MM features:

      has_mobile_money       : binary — 67% of CDR users have no MM record.
        Financial inclusion is a strong wealth proxy. Explicit binary cleanly
        distinguishes unbanked users from MM users with zero recent activity.

      mm_log_avg_amount      : mean(log1p(amount)) per user.
        By Jensen's inequality, mean(log1p(x)) != log1p(mean(x)). Our version
        gives equal per-transaction weight; CIDER's mobilemoney_all_all_amount_mean
        is dominated by large transactions. Captures typical transaction scale.

      mm_large_payment_ratio : max(log1p(amount)) / mean(log1p(amount)).
        Detects a single lump-sum payment far above baseline — consistent with
        funeral costs, medical bills, emergency transfers.

      mm_log_n_txn           : log(1 + number of transactions).
        Transaction frequency. More transactions → more financial activity,
        higher inclusion. CIDER has count features but not this log-transformed form.

    Real schema: sender_msisdn / amount / timestamp.
    """
    mm = mobile_money.copy()

    mm['log_amt'] = np.log1p(mm['amount'])

    mx    = mm.groupby('sender_msisdn')['log_amt'].max()
    mn_a  = mm.groupby('sender_msisdn')['log_amt'].mean()
    ratio = (mx / (mn_a + 1e-9))
    n_txn = mm.groupby('sender_msisdn').size()

    mm_users = set(mm['sender_msisdn'].unique())

    result = pd.DataFrame(index=pd.Index(all_users))
    result['has_mobile_money']       = [1.0 if u in mm_users else 0.0 for u in all_users]
    result['mm_log_avg_amount']      = mn_a.reindex(all_users).fillna(0.0)
    result['mm_large_payment_ratio'] = ratio.reindex(all_users).fillna(0.0)
    result['mm_log_n_txn']           = np.log1p(n_txn.reindex(all_users).fillna(0.0))
    return result


# =============================================================================
# FEATURIZER CLASS
# =============================================================================

COLS = [
    'has_mobile_money',           # MM: binary financial inclusion
    'mm_log_avg_amount',          # MM: mean(log1p(amount))
    'mm_large_payment_ratio',     # MM: max_log / mean_log (lump-sum detector)
    'mm_log_n_txn',               # MM: log1p(n transactions)
]


class mm_features_featurizer:

    def name(self):
        return 'mm_features'

    def featurize(self, cdr=None, mobile_money=None, mobile_data=None,
                  recharges=None, antennas=None, shapefiles=None):

        if cdr is None or len(cdr) == 0:
            return pd.DataFrame(columns=COLS)

        _, _, _, _, _, _, all_users = build_cdr_split(cdr)

        if mobile_money is not None and len(mobile_money) > 0:
            result = mm_features(mobile_money, all_users)
        else:
            result = pd.DataFrame(
                {'has_mobile_money': 0.0, 'mm_log_avg_amount': 0.0,
                 'mm_large_payment_ratio': 0.0, 'mm_log_n_txn': 0.0},
                index=pd.Index(all_users)
            )

        result = result.reindex(all_users).fillna(0.0)
        result.index.name = 'phone_number'
        return result[COLS]


Featurizer = mm_features_featurizer
