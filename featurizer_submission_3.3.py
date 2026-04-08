"""
Social (1):
  regular_contact_loss   — fraction of H1 regular contacts lost in H2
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
# FEATURIZER CLASS
# =============================================================================

COLS = [
    'regular_contact_loss',       # Social: H1→H2 regular contact loss rate
]


class contact_loss:

    def name(self):
        return 'contact_loss'

    def featurize(self, cdr=None, mobile_money=None, mobile_data=None,
                  recharges=None, antennas=None, shapefiles=None):

        if cdr is None or len(cdr) == 0:
            return pd.DataFrame(columns=COLS)

        h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users = build_cdr_split(cdr)

        result = social_features(h1, h2, all_users)
        result = result.reindex(all_users).fillna(0.0)
        result.index.name = 'phone_number'
        return result[COLS]


Featurizer = contact_loss
