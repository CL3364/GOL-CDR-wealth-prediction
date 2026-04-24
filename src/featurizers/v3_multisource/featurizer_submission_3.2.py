"""
CDR behavioral signals (9):
  cdr_log_n_calls            — log1p(total CDR events)
  cdr_active_day_fraction    — fraction of days with at least one event
  cdr_log_n_unique_contacts  — log1p(unique contacts)
  max_gap_normalized         — activity-normalized silence gap
  cdr_log_total_duration     — total call duration sum
  cdr_log_mean_call_duration — log1p(mean call duration)
  cdr_call_fraction          — call/(call+text) ratio
  cdr_burstiness             — CV of raw daily event counts
  has_intl_calls             — binary flag for any international call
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

def activity_features(h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users):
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

      max_gap_normalized        : longest_gap_days * (total_events / n_days).
        Silence severity weighted by baseline activity density. CIDER has max
        interevent time but not activity-normalized.

      cdr_log_total_duration    : log(1 + total call seconds).
        Total voice engagement. CIDER has mean call duration; total = mean * n_calls
        is a nonlinear product Lasso cannot derive from CIDER features alone.

      cdr_log_mean_call_duration : log(1 + mean call duration in seconds).
        Longer average calls indicate stronger social ties and willingness to pay
        for voice airtime — a proxy for disposable income.

      cdr_call_fraction         : n_calls / (n_calls + n_texts + ε).
        Willingness to pay for voice (calls cost airtime; texts are free).
        CIDER has separate call and text counts but not this ratio.

      cdr_burstiness            : CV of raw daily event counts (std / mean).
        Irregular rhythm signals disruption or inability to afford consistent
        airtime. CIDER has no burstiness or coefficient-of-variation feature.

      has_intl_calls            : binary — 1 if user made any international call.
        Access to international calling indicates diaspora connections and
        potential remittance income. Detectable from `international` column.
    """
    n_days = len(all_dates)
    all_cdr = pd.concat([h1, h2])
    all_cdr['date'] = all_cdr['dt'].dt.normalize()

    daily = (
        all_cdr.groupby(['caller_msisdn', 'date']).size()
        .unstack(fill_value=0)
        .reindex(columns=all_dates, fill_value=0)
    )
    date_sets = all_cdr.groupby('caller_msisdn')['dt'].apply(
        lambda x: set(x.dt.normalize().unique())
    )

    # Unique contacts
    unique_contacts = all_cdr.groupby('caller_msisdn')['recipient_msisdn'].nunique()

    # Call / text split — txn_type is always present with values 'call' / 'text'
    calls_df    = all_cdr[all_cdr['txn_type'] == 'call']
    call_counts = calls_df.groupby('caller_msisdn').size()

    # Total call duration (duration is NaN for texts; sum skips NaN)
    dur_by_user = calls_df.groupby('caller_msisdn')['duration'].sum()

    # International calls
    intl_users = set(
        all_cdr[all_cdr['international'] == 1]['caller_msisdn'].unique()
    )

    records = {}
    for user in all_users:
        if user in daily.index:
            s = daily.loc[user].values.astype(float)
        else:
            s = np.zeros(n_days)
        total = s.sum()

        cdr_burstiness = float(s.std() / (s.mean() + 1e-9))

        ds               = date_sets.get(user, set())
        active_days      = len(ds)
        active_day_frac  = active_days / n_days

        gap            = max_silence_gap(ds, all_dates)
        events_per_day = total / n_days
        max_gap_norm   = float(gap * events_per_day)

        n_calls    = int(call_counts.get(user, 0))
        call_frac  = n_calls / (total + 1e-9)
        dur_total  = float(dur_by_user.get(user, 0.0))
        if n_calls > 0:
            mean_dur = dur_total / n_calls
        else:
            mean_dur = 0.0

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
# FEATURIZER CLASS
# =============================================================================

COLS = [
    'cdr_log_n_calls',            # CDR: log1p(total events)
    'cdr_active_day_fraction',    # CDR: fraction of active days
    'cdr_log_n_unique_contacts',  # CDR: log1p(unique contacts)
    'max_gap_normalized',         # CDR: activity-normalized silence gap
    'cdr_log_total_duration',     # CDR: total call duration sum
    'cdr_log_mean_call_duration', # CDR: log1p(mean call duration)
    'cdr_call_fraction',          # CDR: call/(call+text) ratio
    'cdr_burstiness',             # CDR: CV of raw daily event counts
    'has_intl_calls',             # CDR: binary international call flag
]


class cdr_features:

    def name(self):
        return 'cdr_features'

    def featurize(self, cdr=None, mobile_money=None, mobile_data=None,
                  recharges=None, antennas=None, shapefiles=None):

        if cdr is None or len(cdr) == 0:
            return pd.DataFrame(columns=COLS)

        h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users = build_cdr_split(cdr)

        result = activity_features(h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users)
        result = result.reindex(all_users).fillna(0.0)
        result.index.name = 'phone_number'
        return result[COLS]


Featurizer = cdr_features
