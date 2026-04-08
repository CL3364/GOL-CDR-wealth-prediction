"""
Mobile data (2):
  log_mdata_volume       — log1p(total data volume)
  mdata_burstiness       — CV of log1p daily data volume; CIDER has abs std only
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
# FEATURIZER CLASS
# =============================================================================

COLS = [
    'log_mdata_volume',           # Mobile data: log1p(total volume)
    'mdata_burstiness',           # Mobile data: CV of log1p daily volume
]


class mdata_features:

    def name(self):
        return 'mdata_features'

    def featurize(self, cdr=None, mobile_money=None, mobile_data=None,
                  recharges=None, antennas=None, shapefiles=None):

        if cdr is None or len(cdr) == 0:
            return pd.DataFrame(columns=COLS)

        _, _, _, _, _, _, all_users = build_cdr_split(cdr)

        if mobile_data is not None and len(mobile_data) > 0:
            result = mobiledata_features(mobile_data, all_users)
        else:
            result = pd.DataFrame(
                {'log_mdata_volume': 0.0, 'mdata_burstiness': 0.0},
                index=pd.Index(all_users)
            )

        result = result.reindex(all_users).fillna(0.0)
        result.index.name = 'phone_number'
        return result[COLS]


Featurizer = mdata_features
