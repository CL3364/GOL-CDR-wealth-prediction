
#------ YOUR FEATURIZER HERE ----------
# Approach: Feature Propagation (1-hop + 2-hop neighbor averaging)
#
# Core idea: "You are who your contacts are."
# For each phone, compute the average CDR statistics of its 1-hop neighbors
# (direct contacts) and 2-hop neighbors (contacts-of-contacts).
#
# H0 = raw CDR features per node (call count, duration, diversity, etc.)
# H1 = A_norm @ H0  — mean of 1-hop neighbors' features
# H2 = A_norm @ H1  — mean of 2-hop neighbors' features
#
# This propagation is equivalent to 2 layers of a GCN encoder with identity weights.
# No training needed — purely structural, deterministic, scipy-only.
#
# Hypothesis: wealthy users tend to call other wealthy users (social homophily),
# so a user's neighbor-average CDR stats encode neighborhood wealth.
#
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import StandardScaler


class Featurizer:

    def name(self):
        return 'feat_propagation_v4.2'

    def featurize(
        self,
        cdr=None,
        mobile_money=None,
        mobile_data=None,
        recharges=None,
        antennas=None,
        shapefiles=None
    ):
        if cdr is None or len(cdr) == 0:
            return pd.DataFrame()

        caller_col    = self._col(cdr, ['caller_msisdn', 'caller_id', 'phone_number'])
        recipient_col = self._col(cdr, ['recipient_msisdn', 'recipient_id', 'callee_msisdn'])
        if not caller_col or not recipient_col:
            return pd.DataFrame()

        # ── Build node index ────────────────────────────────────────────────
        phones = pd.Index(
            pd.concat([cdr[caller_col], cdr[recipient_col]]).dropna().unique()
        )
        p2i = {p: i for i, p in enumerate(phones)}
        N   = len(phones)

        cdr = cdr.copy()
        dur_col = self._col(cdr, ['duration'])
        if dur_col:
            cdr[dur_col] = pd.to_numeric(cdr[dur_col], errors='coerce').fillna(0)
        intl_col = self._col(cdr, ['international'])
        if intl_col:
            cdr[intl_col] = pd.to_numeric(cdr[intl_col], errors='coerce').fillna(0)

        # ── CDR node features (H0) ──────────────────────────────────────────
        ns = pd.DataFrame(index=phones); ns.index.name = 'phone'

        out_agg = {'call_count': (caller_col, 'count')}
        if dur_col:
            out_agg['total_dur'] = (dur_col, 'sum')
            out_agg['avg_dur']   = (dur_col, 'mean')
        if intl_col:
            out_agg['intl_ratio'] = (intl_col, 'mean')

        out_df = cdr.groupby(caller_col).agg(**out_agg).rename_axis('phone')
        in_deg = cdr.groupby(recipient_col).size().rename('in_degree').rename_axis('phone')
        n_uni  = cdr.groupby(caller_col)[recipient_col].nunique().rename('n_unique').rename_axis('phone')

        ns = ns.join(out_df).join(in_deg).join(n_uni).fillna(0)
        ns['out_degree'] = ns['call_count']
        ns['degree']     = ns.get('in_degree', 0) + ns['out_degree']

        if mobile_money is not None:
            mm_phones = set()
            for c in ('sender_msisdn', 'caller_id'):
                if c in mobile_money.columns:
                    mm_phones.update(mobile_money[c].dropna().unique())
            ns['has_mm'] = ns.index.isin(mm_phones).astype(float)
        else:
            ns['has_mm'] = 0.0

        # Antenna diversity
        ant_col = self._col(cdr, ['caller_antenna_id', 'antenna_id', 'site_id'])
        if ant_col:
            ant_div = cdr.groupby(caller_col)[ant_col].nunique().rename_axis('phone')
            ns = ns.join(ant_div.rename('ant_div')).fillna(0)
        else:
            ns['ant_div'] = 0.0

        feat_cols = [c for c in ns.columns if c != 'phone']
        H0 = StandardScaler().fit_transform(ns[feat_cols].values.astype(float))

        # ── Normalized adjacency (with self-loops for stable propagation) ───
        ep  = cdr[[caller_col, recipient_col]].dropna().drop_duplicates()
        si  = np.array([p2i[p] for p in ep[caller_col]  if p in p2i])
        di  = np.array([p2i[p] for p in ep[recipient_col] if p in p2i])
        sa  = np.concatenate([si, di]); da = np.concatenate([di, si])
        A   = sp.coo_matrix((np.ones(len(sa)), (sa, da)), shape=(N, N)).tocsr()
        A.data = np.ones_like(A.data)
        A   = A + sp.eye(N)   # self-loops
        dg  = np.array(A.sum(axis=1)).flatten()
        Ds  = sp.diags(dg ** -0.5)
        An  = Ds @ A @ Ds     # D^{-1/2} A D^{-1/2}

        # ── Feature propagation ─────────────────────────────────────────────
        H1 = An @ H0    # 1-hop: average of neighbors' CDR stats
        H2 = An @ H1    # 2-hop: average of neighbors-of-neighbors' CDR stats

        h1_cols = [f'h1_{c}' for c in feat_cols]
        h2_cols = [f'h2_{c}' for c in feat_cols]
        prop_df = pd.DataFrame(
            np.hstack([H1, H2]), index=phones,
            columns=h1_cols + h2_cols
        )
        prop_df.index.name = 'phone_number'
        prop_df['prop_in_graph'] = 1.0

        # ── Mobile money direct features ────────────────────────────────────
        mm_df = self._mobile_money(mobile_money)

        out = prop_df
        if mm_df is not None:
            out = out.join(mm_df, how='left')

        return out.fillna(0.0)

    def _mobile_money(self, mobile_money):
        if mobile_money is None or len(mobile_money) == 0:
            return None
        sender_col = self._col(mobile_money,
                               ['sender_msisdn', 'caller_id', 'phone_number'])
        amt_col    = self._col(mobile_money, ['amount'])
        if not sender_col or not amt_col:
            return None
        mm = mobile_money.copy()
        mm['_amt'] = pd.to_numeric(mm[amt_col], errors='coerce').fillna(0)
        stats = mm.groupby(sender_col)['_amt'].agg(
            _n='count', _total='sum', _mean='mean'
        ).rename_axis('phone_number')
        out = pd.DataFrame(index=stats.index)
        out['mm_log_total'] = np.log1p(stats['_total'])
        out['mm_log_n_txn'] = np.log1p(stats['_n'])
        out['mm_log_avg']   = np.log1p(stats['_mean'])
        out['has_mobile_money'] = 1.0
        out.index.name = 'phone_number'
        return out

    def _col(self, df, candidates):
        for c in candidates:
            if df is not None and c in df.columns:
                return c
        return None
