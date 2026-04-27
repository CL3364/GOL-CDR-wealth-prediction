"""
featurizer_submission_7.48.py
Feature 48: Bandicoot Feature Suite (reference subset)
Standalone submission - extracted from featurizer_submission_7.py
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, eigs, expm_multiply
from scipy.sparse.csgraph import shortest_path, connected_components, breadth_first_order
from scipy.stats import entropy as shannon_entropy
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class Featurizer:

    def name(self):
        return 'g48_bandicoot_feature_suite_reference_subset'

    def _col(self, df, candidates):
        if df is None:
            return None
        for c in candidates:
            if c in df.columns:
                return c
        return None

    def featurize(self, cdr=None, mobile_money=None, mobile_data=None,
                  recharges=None, antennas=None, shapefiles=None):

        if cdr is None or len(cdr) == 0:
            return pd.DataFrame()

        caller_col    = self._col(cdr, ['caller_msisdn', 'caller_id', 'phone_number'])
        recipient_col = self._col(cdr, ['recipient_msisdn', 'recipient_id'])
        dt_col        = self._col(cdr, ['datetime', 'timestamp', 'date'])
        dur_col       = self._col(cdr, ['duration'])
        ant_col       = self._col(cdr, ['caller_antenna_id', 'antenna_id', 'site_id'])
        type_col      = self._col(cdr, ['txn_type', 'call_type', 'type'])
        intl_col      = self._col(cdr, ['international'])
        region_col    = self._col(cdr, ['region'])
        prefecture_col= self._col(cdr, ['prefecture'])
        canton_col    = self._col(cdr, ['canton'])
        if caller_col is None or recipient_col is None:
            return pd.DataFrame()

        cdr = cdr.copy()
        if dt_col:
            cdr['_dt']  = pd.to_datetime(cdr[dt_col], errors='coerce')
            cdr['_day'] = cdr['_dt'].dt.normalize()
            cdr['_hr']  = cdr['_dt'].dt.hour.fillna(-1).astype(int)
        if dur_col:
            cdr[dur_col] = pd.to_numeric(cdr[dur_col], errors='coerce').fillna(0.0)
        if intl_col:
            cdr[intl_col] = pd.to_numeric(cdr[intl_col], errors='coerce').fillna(0.0)

        if type_col:
            call_mask = cdr[type_col].astype(str).str.lower().str.contains('call', na=False)
            cdr_calls = cdr[call_mask] if call_mask.sum() > 0 else cdr
            cdr_text  = cdr[~call_mask]
        else:
            cdr_calls = cdr
            cdr_text  = cdr.iloc[0:0]

        phones = pd.Index(
            pd.concat([cdr[caller_col], cdr[recipient_col]]).dropna().unique()
        )
        N   = len(phones)
        p2i = {p: i for i, p in enumerate(phones)}

        SMALL = 3000
        MED   = 50000
        LARGE = 500000

        edge_all = cdr[[caller_col, recipient_col]].dropna()
        edge_grp = (edge_all.groupby([caller_col, recipient_col])
                            .size()
                            .reset_index(name='ncalls'))
        si = edge_grp[caller_col].map(p2i).values
        di = edge_grp[recipient_col].map(p2i).values
        wt = np.log1p(edge_grp['ncalls'].values.astype(float))
        A_dir = sp.coo_matrix((wt, (si, di)), shape=(N, N)).tocsr()
        A_dir.sum_duplicates()
        A_sym = (A_dir + A_dir.T).tocsr()
        A_bin = (A_sym > 0).astype(float).tocsr()
        A_bin.setdiag(0); A_bin.eliminate_zeros()
        deg_bin = np.array(A_bin.sum(axis=1)).flatten()
        deg_w   = np.array(A_sym.sum(axis=1)).flatten()
        deg_in  = np.array(A_dir.sum(axis=0)).flatten()
        deg_out = np.array(A_dir.sum(axis=1)).flatten()
        d_safe = np.maximum(deg_w, 1e-12)
        P = sp.diags(1.0 / d_safe) @ A_sym

        feat = pd.DataFrame(index=phones)
        feat.index.name = 'phone_number'

        def put(col, arr):
            arr = np.asarray(arr, dtype=float).flatten()
            if arr.shape[0] != N:
                arr = np.zeros(N)
            feat[col] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        # -------- 48. Bandicoot Feature Suite (reference subset) --------
        # bandicoot (de Montjoye et al. JMLR 2016) operationalises 1,400
        # CDR features. We recover the strongest per-user subset: active
        # days, percent nocturnal, percent initiated, call/SMS balance.
        try:
            bc_active = np.zeros(N); bc_noct = np.zeros(N)
            bc_init   = np.zeros(N); bc_callsms = np.zeros(N)
            if dt_col:
                obs_days = max((cdr['_dt'].max() - cdr['_dt'].min()).days + 1, 1)
                g_all = cdr.groupby(caller_col)
                act = g_all['_day'].nunique()
                bc_active[[p2i[k] for k in act.index if k in p2i]] = \
                    (act.values / obs_days)[:len(act)] if len(act) > 0 else 0.0
                # nocturnal: hour in [0..5] or [22..23]
                is_noct = ((cdr['_hr'] < 6) | (cdr['_hr'] >= 22)).astype(float)
                noct_frac = cdr.assign(_noct=is_noct).groupby(caller_col)['_noct'].mean()
                for k, v in noct_frac.items():
                    if k in p2i: bc_noct[p2i[k]] = v
                # percent initiated = n_out / (n_in + n_out)
                n_out_c = cdr.groupby(caller_col).size()
                n_in_c  = cdr.groupby(recipient_col).size()
                for p in phones:
                    if p not in p2i: continue
                    o = n_out_c.get(p, 0); i_ = n_in_c.get(p, 0)
                    bc_init[p2i[p]] = o / (o + i_ + 1e-9)
                # call-vs-text balance
                if type_col:
                    g_call = cdr_calls.groupby(caller_col).size()
                    g_all2 = cdr.groupby(caller_col).size()
                    ratio = g_call / g_all2.clip(lower=1)
                    for k, v in ratio.items():
                        if k in p2i: bc_callsms[p2i[k]] = v
            put('bc_active_day_frac', bc_active)
            put('bc_percent_nocturnal', bc_noct)
            put('bc_percent_initiated', bc_init)
            put('bc_call_vs_sms', bc_callsms)
        except Exception:
            put('bc_active_day_frac', np.zeros(N))
            put('bc_percent_nocturnal', np.zeros(N))
            put('bc_percent_initiated', np.zeros(N))
            put('bc_call_vs_sms', np.zeros(N))

        return feat.fillna(0.0)
