"""
Features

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

Social (1):
  regular_contact_loss   — fraction of H1 regular contacts lost in H2

Mobile money (4):
  has_mobile_money       — binary financial inclusion flag
  mm_log_avg_amount      — mean(log1p(amount)); differs from log1p(mean)
  mm_large_payment_ratio — max_log/mean_log; nonlinear ratio unavailable from CIDER max/mean
  mm_log_n_txn           — log1p(number of mobile money transactions)

Mobile data (2):
  log_mdata_volume       — log1p(total data volume)
  mdata_burstiness       — CV of log1p daily data volume; CIDER has abs std only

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
# B. SOCIAL CONTACT
# =============================================================================

def social_features(h1, h2, all_users):
    """
    1 feature:

      regular_contact_loss : fraction of contacts called ≥ 2x in H1 who vanish in H2.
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

def mobiledata_features(mobile_data, all_users):
    """
    2 features:

      log_mdata_volume  : log(1 + total data volume).
        Total data consumption. Proxy for smartphone ownership and data plan
        affordability. CIDER has daily std but not total volume.

      mdata_burstiness : CV of log1p daily data volume (std / mean).
        Irregular data usage (burst when buying a 1-day bundle, then silence)
        signals poverty; consistent daily usage signals a monthly plan and
        stable income. Log1p applied before CV because data volume has large
        absolute range (3 MB vs 3,000 MB), unlike CDR event counts.
        CIDER has mobiledata_std_daily_volume (absolute std) but not the
        normalized CV of the log-transformed series.

    Real schema: subscriber_id / volume / datetime.
    """
    md = mobile_data.copy()
    md['dt']   = pd.to_datetime(md['datetime'])
    md['date'] = md['dt'].dt.normalize()
    min_dt = md['dt'].min(); max_dt = md['dt'].max()
    all_dates_md = pd.date_range(min_dt.normalize(), max_dt.normalize(), freq='D')
    daily_md = (
        md.groupby(['subscriber_id', 'date'])['volume'].sum()
        .unstack(fill_value=0)
        .reindex(columns=all_dates_md, fill_value=0)
    )

    # Total volume per user
    total_vol = md.groupby('subscriber_id')['volume'].sum()

    log_vol = {}
    burst = {}
    for user in daily_md.index:
        log_s         = np.log1p(daily_md.loc[user].values.astype(float))
        burst[user]   = float(log_s.std() / (log_s.mean() + 1e-9))
        log_vol[user] = float(np.log1p(total_vol.get(user, 0.0)))

    result = pd.DataFrame(index=pd.Index(all_users))
    result['log_mdata_volume'] = pd.Series(log_vol).reindex(all_users).fillna(0.0)
    result['mdata_burstiness'] = pd.Series(burst).reindex(all_users).fillna(0.0)
    return result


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
    'cdr_log_n_calls',            # CDR: log1p(total events)
    'cdr_active_day_fraction',    # CDR: fraction of active days
    'cdr_log_n_unique_contacts',  # CDR: log1p(unique contacts)
    'max_gap_normalized',         # CDR: activity-normalized silence gap
    'cdr_log_total_duration',     # CDR: total call duration sum
    'cdr_log_mean_call_duration', # CDR: log1p(mean call duration)
    'cdr_call_fraction',          # CDR: call/(call+text) ratio
    'cdr_burstiness',             # CDR: CV of raw daily event counts
    'has_intl_calls',             # CDR: binary international call flag
    'regular_contact_loss',       # Social: H1→H2 regular contact loss rate
    'has_mobile_money',           # MM: binary financial inclusion
    'mm_log_avg_amount',          # MM: mean(log1p(amount))
    'mm_large_payment_ratio',     # MM: max_log / mean_log (lump-sum detector)
    'mm_log_n_txn',               # MM: log1p(n transactions)
    'log_mdata_volume',           # Mobile data: log1p(total volume)
    'mdata_burstiness',           # Mobile data: CV of log1p daily volume
]


class Featurizer:

    def name(self):
        return 'usage_features'

    def featurize(self, cdr=None, mobile_money=None, mobile_data=None,
                  recharges=None, antennas=None, shapefiles=None):

        if cdr is None or len(cdr) == 0:
            return pd.DataFrame(columns=COLS)

        h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users = build_cdr_split(cdr)

        act = activity_features(h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users)
        soc = social_features(h1, h2, all_users)

        if mobile_money is not None and len(mobile_money) > 0:
            mm = mm_features(mobile_money, all_users)
        else:
            mm = pd.DataFrame(
                {'has_mobile_money': 0.0, 'mm_log_avg_amount': 0.0,
                 'mm_large_payment_ratio': 0.0, 'mm_log_n_txn': 0.0},
                index=pd.Index(all_users)
            )

        if mobile_data is not None and len(mobile_data) > 0:
            md = mobiledata_features(mobile_data, all_users)
        else:
            md = pd.DataFrame(
                {'log_mdata_volume': 0.0, 'mdata_burstiness': 0.0},
                index=pd.Index(all_users)
            )

        result = pd.concat([act, soc, mm, md], axis=1).reindex(all_users).fillna(0.0)
        result.index.name = 'phone_number'
        return result[COLS]
