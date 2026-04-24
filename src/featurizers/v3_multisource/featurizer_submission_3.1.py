"""
Shock Detection Features

CDR behavioral signals (9):
  cdr_log_n_calls            — log1p(total CDR events)
  cdr_active_day_fraction    — fraction of days with at least one event
  cdr_log_n_unique_contacts  — log1p(unique contacts)
  max_gap_normalized         — activity-normalized silence gap
  cdr_log_total_duration     — total call duration sum (CIDER has mean only)
  cdr_log_mean_call_duration — log1p(mean call duration)
  cdr_call_fraction          — call/(call+text) ratio
  cdr_burstiness             — CV of recency-convolved log1p daily activity
  has_intl_calls             — binary flag for any international call

Social (1):
  regular_contact_loss   — fraction of H1 regular contacts lost in H2

Mobile money (4):
  has_mobile_money       — binary financial inclusion flag
  mm_log_avg_amount      — mean(log1p(amount)); differs from log1p(mean) by Jensen's inequality
  mm_large_payment_ratio — max_log/mean_log; nonlinear ratio unavailable from CIDER max/mean
  mm_log_n_txn           — log1p(number of mobile money transactions)

Mobile data (2):
  log_mdata_volume       — log1p(total data volume)
  mdata_burstiness       — CV of recency-log1p data; CIDER has abs std only

"""
import numpy as np
import pandas as pd


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def max_silence_gap(date_set, all_dates):
    """Longest consecutive-day run with zero CDR activity."""
    gap = 0
    cur = 0
    for d in all_dates:
        if d in date_set:
            gap = max(gap, cur)
            cur = 0
        else:
            cur += 1
    return max(gap, cur)


# =============================================================================
# CDR CONVOLUTION UTILITIES
# =============================================================================

def conv1d_padded(signal, kernel):
    """Convolve signal with kernel; pad left edge with signal mean to preserve length."""
    pad = len(kernel) - 1
    mean_val = float(signal.mean()) if signal.mean() > 0 else 0.0
    padded = np.concatenate([np.full(pad, mean_val), signal])
    return pd.Series(np.convolve(padded, kernel[::-1], mode='valid'))


def exponential_decay_kernel(size, tau=10.0):
    """
    Recency kernel of length `size`.  After [::-1] flip the LAST element
    (most recent day) carries the highest weight — recent activity scores higher.
    """
    x = np.arange(size, dtype=float)
    k = np.exp(-x / tau)
    k /= k.sum()
    return k[::-1]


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
# A. CDR BEHAVIORAL FEATURES
# =============================================================================

def shock_activity_features(h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users):
    """
    9 CDR features:

      cdr_log_n_calls           : log(1 + total CDR events).
        Total activity volume. CIDER does not expose raw event counts directly.

      cdr_active_day_fraction   : days_with_activity / n_days.
        Regularity of usage. Users active only 10% of days may be low-income
        or rationing airtime. CIDER has no activity-day fraction feature.

      cdr_log_n_unique_contacts : log(1 + unique contacts).
        Social network breadth. Larger network → more remittance pathways,
        job referrals, safety net. CIDER has contact counts but log1p form
        is a nonlinear transformation Lasso cannot derive.

      max_gap_normalized        : longest_gap_days × (total_events / n_days).
        Silence severity weighted by baseline activity density. CIDER has max
        interevent time but not activity-normalized.

      cdr_log_total_duration    : log(1 + total call seconds).
        Total voice engagement. CIDER has mean call duration; total = mean × n_calls
        is a nonlinear product Lasso cannot derive from CIDER features alone.

      cdr_log_mean_call_duration : log(1 + mean call duration in seconds).
        Longer average calls indicate stronger social ties and willingness to pay
        for voice airtime — a proxy for disposable income.

      cdr_call_fraction         : n_calls / (n_calls + n_texts + ε).
        Willingness to pay for voice (calls cost airtime; texts are free).
        CIDER has separate call and text counts but not this ratio.

      cdr_burstiness            : CV of recency-convolved daily log1p event counts.
        std / mean of the recency-weighted signal. Irregular rhythm signals
        disruption or inability to afford consistent airtime. CIDER has no
        burstiness or coefficient-of-variation feature.

      has_intl_calls            : binary — 1 if user made any international call.
        Access to international calling indicates diaspora connections and
        potential remittance income. Detectable from `international` column.
    """
    n_days = len(all_dates)
    all_cdr = pd.concat([h1, h2])
    all_cdr['_date'] = all_cdr['dt'].dt.normalize()

    daily = (
        all_cdr.groupby(['caller_msisdn', '_date']).size()
        .unstack(fill_value=0)
        .reindex(columns=all_dates, fill_value=0)
    )
    date_sets = all_cdr.groupby('caller_msisdn')['dt'].apply(
        lambda x: set(x.dt.normalize().unique())
    )

    # Unique contacts
    unique_contacts = all_cdr.groupby('caller_msisdn')['recipient_msisdn'].nunique()

    # Call / text split
    if 'txn_type' in all_cdr.columns:
        calls_df    = all_cdr[all_cdr['txn_type'] == 'call']
        call_counts = calls_df.groupby('caller_msisdn').size()
    else:
        calls_df    = all_cdr
        call_counts = all_cdr.groupby('caller_msisdn').size()

    # Total call duration
    if 'duration' in all_cdr.columns and len(calls_df) > 0:
        dur_by_user = calls_df.groupby('caller_msisdn')['duration'].sum()
    else:
        dur_by_user = pd.Series(0.0, index=all_cdr['caller_msisdn'].unique())

    # International calls
    if 'international' in all_cdr.columns:
        intl_users = set(
            all_cdr[all_cdr['international'] == 1]['caller_msisdn'].unique()
        )
    else:
        intl_users = set()

    # Recency kernel
    kernel = exponential_decay_kernel(min(n_days, 14), tau=10.0)

    records = {}
    for user in all_users:
        s     = daily.loc[user].values.astype(float) if user in daily.index else np.zeros(n_days)
        total = s.sum()
        log_s = np.log1p(s)

        recency_map    = conv1d_padded(log_s, kernel)
        rm_mean        = recency_map.mean() + 1e-9
        cdr_burstiness = float(recency_map.std() / rm_mean)

        ds               = date_sets.get(user, set())
        active_days      = len(ds)
        active_day_frac  = active_days / n_days

        gap            = max_silence_gap(ds, all_dates)
        events_per_day = total / n_days
        max_gap_norm   = float(gap * events_per_day)

        n_calls    = int(call_counts.get(user, 0))
        call_frac  = n_calls / (total + 1e-9)
        dur_total  = float(dur_by_user.get(user, 0.0))
        mean_dur   = dur_total / n_calls if n_calls > 0 else 0.0

        n_unique = int(unique_contacts.get(user, 0))

        records[user] = {
            'cdr_log_n_calls':            float(np.log1p(total)),
            'cdr_active_day_fraction':    float(active_day_frac),
            'cdr_log_n_unique_contacts':  float(np.log1p(n_unique)),
            'max_gap_normalized':         max_gap_norm,
            'cdr_log_total_duration':     float(np.log1p(dur_total)),
            'cdr_log_mean_call_duration': float(np.log1p(mean_dur)),
            'cdr_call_fraction':          float(call_frac),
            'cdr_burstiness':             cdr_burstiness,
            'has_intl_calls':             1.0 if user in intl_users else 0.0,
        }

    return pd.DataFrame.from_dict(records, orient='index')


# =============================================================================
# B. SOCIAL CONTACT SHOCK FEATURES
# =============================================================================

def shock_social_features(h1, h2, all_users):
    """
    1 feature:

      regular_contact_loss : fraction of contacts called ≥ 2× in H1 who vanish in H2.
        Regular contacts (≥2 calls in H1) filter one-off contacts and focus on strong
        ties. Losing a regular contact signals death, migration, or severe social
        disruption — with direct economic consequences (loss of safety net, remittances).
        CIDER has no temporal contact retention / churn feature.
    """
    h1_cc = h1.groupby(['caller_msisdn', 'recipient_msisdn']).size()
    h2_contacts_by_user = h2.groupby('caller_msisdn')['recipient_msisdn'].apply(set)

    reg_loss = {}
    for user in all_users:
        if user in h1_cc.index.get_level_values(0):
            user_cc = h1_cc[user]
            reg_set = set(user_cc[user_cc >= 2].index)
        else:
            reg_set = set()
        h2s = h2_contacts_by_user.get(user, set())
        reg_loss[user] = len(reg_set - h2s) / len(reg_set) if reg_set else 0.0

    return pd.DataFrame({'regular_contact_loss': reg_loss}).reindex(all_users).fillna(0.0)


# =============================================================================
# C. MOBILE DATA FEATURES
# =============================================================================

def shock_mobiledata_features(mobile_data, all_users):
    """
    2 features (no CIDER equivalent):

      log_mdata_volume  : log(1 + total data volume).
        Total data consumption. Proxy for smartphone ownership and data plan
        affordability. CIDER has daily std but not total volume.

      mdata_burstiness : CV of recency-decay-convolved daily log1p data volume.
        std(recency_log1p) / mean(recency_log1p). Irregular data usage (burst when
        buying a 1-day bundle, then silence) signals poverty; consistent daily usage
        signals a monthly plan and stable income.
        CIDER has mobiledata_std_daily_volume (absolute std) but not the normalized
        CV of the log-transformed recency-weighted series.

    Schema detection handles Togo ('caller_id'/'volume'/'timestamp') and variants.
    """
    md = mobile_data.copy()
    _user_cands = ["caller_id", "phone_number", "msisdn", "subscriber_id", "user_id"]
    _vol_cands  = ["volume", "data_volume", "mb_used", "bytes"]
    _time_cands = ["timestamp", "datetime", "date"]
    user_col = next((c for c in _user_cands if c in md.columns), None)
    vol_col  = next((c for c in _vol_cands  if c in md.columns), None)
    time_col = next((c for c in _time_cands if c in md.columns), None)
    if user_col is None or vol_col is None or time_col is None:
        return pd.DataFrame(
            {'log_mdata_volume': 0.0, 'mdata_burstiness': 0.0},
            index=pd.Index(all_users)
        )

    md['dt']   = pd.to_datetime(md[time_col])
    md['_date'] = md['dt'].dt.normalize()
    min_dt = md['dt'].min(); max_dt = md['dt'].max()
    all_dates_md = pd.date_range(min_dt.normalize(), max_dt.normalize(), freq='D')
    n_days_md    = len(all_dates_md)
    daily_md = (
        md.groupby([user_col, '_date'])[vol_col].sum()
        .unstack(fill_value=0)
        .reindex(columns=all_dates_md, fill_value=0)
    )

    # Total volume per user
    total_vol = md.groupby(user_col)[vol_col].sum()

    kernel = exponential_decay_kernel(min(n_days_md, 14), tau=10.0)
    log_vol = {}
    burst = {}
    for user in daily_md.index:
        s    = daily_md.loc[user].values.astype(float)
        rm   = conv1d_padded(np.log1p(s), kernel)
        rm_m = rm.mean() + 1e-9
        burst[user]   = float(rm.std() / rm_m)
        log_vol[user] = float(np.log1p(total_vol.get(user, 0.0)))

    result = pd.DataFrame(index=pd.Index(all_users))
    result['log_mdata_volume'] = pd.Series(log_vol).reindex(all_users).fillna(0.0)
    result['mdata_burstiness'] = pd.Series(burst).reindex(all_users).fillna(0.0)
    return result


# =============================================================================
# D. MOBILE MONEY FEATURES
# =============================================================================

def shock_mm_features(mobile_money, all_users):
    """
    4 MM features (no CIDER equivalent in this form):

      has_mobile_money       : binary — 67% of CDR users have no MM record.
        Financial inclusion is a strong wealth proxy. Explicit binary cleanly
        distinguishes unbanked users from MM users with zero recent activity.

      mm_log_avg_amount      : mean(log1p(amount)) per user.
        By Jensen's inequality, mean(log1p(x)) ≠ log1p(mean(x)). Our version
        gives equal per-transaction weight; CIDER's mobilemoney_all_all_amount_mean
        is dominated by large transactions. Captures typical transaction scale.

      mm_large_payment_ratio : max(log1p(amount)) / mean(log1p(amount)).
        Detects a single lump-sum payment far above baseline — consistent with
        funeral costs, medical bills, emergency transfers. CIDER has max and mean
        separately; the ratio is a nonlinear combination Lasso cannot derive.

      mm_log_n_txn           : log(1 + number of transactions).
        Transaction frequency. More transactions → more financial activity,
        higher inclusion. CIDER has count features but not this log-transformed form.

    Schema detection handles Togo ('caller_id'/'timestamp') and Malawi variants.
    """
    mm = mobile_money.copy()

    _user_cands = ["caller_id", "phone_number", "msisdn", "subscriber_id",
                   "user_id", "sender_msisdn"]
    _time_cands = ["timestamp", "datetime", "date", "txn_date", "transaction_date"]
    user_col = next((c for c in _user_cands if c in mm.columns), None)
    time_col = next((c for c in _time_cands if c in mm.columns), None)
    if user_col is None or time_col is None:
        raise KeyError(
            f"Could not detect user/time columns. Columns found: {list(mm.columns)}"
        )

    mm['_log_amt'] = np.log1p(mm['amount'])

    mx    = mm.groupby(user_col)['_log_amt'].max()
    mn_a  = mm.groupby(user_col)['_log_amt'].mean()
    ratio = (mx / (mn_a + 1e-9))
    n_txn = mm.groupby(user_col).size()

    mm_users = set(mm[user_col].unique())

    result = pd.DataFrame(index=pd.Index(all_users))
    result['has_mobile_money']       = [1.0 if u in mm_users else 0.0 for u in all_users]
    result['mm_log_avg_amount']      = mn_a.reindex(all_users).fillna(0.0)
    result['mm_large_payment_ratio'] = ratio.reindex(all_users).fillna(0.0)
    result['mm_log_n_txn']           = np.log1p(n_txn.reindex(all_users).fillna(0.0))
    return result


# =============================================================================
# FEATURIZER CLASS
# =============================================================================

_COLS = [
    'cdr_log_n_calls',            # CDR: log1p(total events)
    'cdr_active_day_fraction',    # CDR: fraction of active days
    'cdr_log_n_unique_contacts',  # CDR: log1p(unique contacts)
    'max_gap_normalized',         # CDR: activity-normalized silence gap
    'cdr_log_total_duration',     # CDR: total call duration sum
    'cdr_log_mean_call_duration', # CDR: log1p(mean call duration)
    'cdr_call_fraction',          # CDR: call/(call+text) ratio
    'cdr_burstiness',             # CDR: CV of recency-convolved log1p activity
    'has_intl_calls',             # CDR: binary international call flag
    'regular_contact_loss',       # Social: H1→H2 regular contact loss rate
    'has_mobile_money',           # MM: binary financial inclusion
    'mm_log_avg_amount',          # MM: mean(log1p(amount))
    'mm_large_payment_ratio',     # MM: max_log / mean_log (lump-sum detector)
    'mm_log_n_txn',               # MM: log1p(n transactions)
    'log_mdata_volume',           # Mobile data: log1p(total volume)
    'mdata_burstiness',           # Mobile data: CV of recency-log1p volume
]


class Featurizer:

    def name(self):
        return 'shock_detection'

    def featurize(self, cdr=None, mobile_money=None, mobile_data=None,
                  recharges=None, antennas=None, shapefiles=None):

        if cdr is None or len(cdr) == 0:
            return pd.DataFrame(columns=_COLS)

        h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users = build_cdr_split(cdr)

        act = shock_activity_features(h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users)
        soc = shock_social_features(h1, h2, all_users)

        if mobile_money is not None and len(mobile_money) > 0:
            mm = shock_mm_features(mobile_money, all_users)
        else:
            mm = pd.DataFrame(
                {'has_mobile_money': 0.0, 'mm_log_avg_amount': 0.0,
                 'mm_large_payment_ratio': 0.0, 'mm_log_n_txn': 0.0},
                index=pd.Index(all_users)
            )

        if mobile_data is not None and len(mobile_data) > 0:
            md = shock_mobiledata_features(mobile_data, all_users)
        else:
            md = pd.DataFrame(
                {'log_mdata_volume': 0.0, 'mdata_burstiness': 0.0},
                index=pd.Index(all_users)
            )

        result = pd.concat([act, soc, mm, md], axis=1).reindex(all_users).fillna(0.0)
        result.index.name = 'phone_number'
        return result[_COLS]
