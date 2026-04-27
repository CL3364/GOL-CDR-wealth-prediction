"""
featurizer_submission_7.52.py
Feature 52: Geographic / Spatial Auxiliary Graph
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
        return 'g52_geographic_spatial_auxiliary_graph'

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

        # -------- 52. Geographic / Spatial Auxiliary Graph --------
        # Bipartite user-tower projection: a 2-d embedding of the
        # user-prefecture incidence matrix (with optional mobile-money
        # overlay). Gives geographic-prior features ready to fuse with
        # the call-graph signal.
        try:
            geo = np.zeros((N, 2)); mm_flag = np.zeros(N); mm_log_tot = np.zeros(N)
            if prefecture_col:
                pref_idx = cdr[[caller_col, prefecture_col]].dropna()
                p_map = {p: i for i, p in enumerate(pd.unique(pref_idx[prefecture_col]))}
                u_idx = pref_idx[caller_col].map(p2i).astype(int)
                a_idx = pref_idx[prefecture_col].map(p_map).astype(int)
                data = np.ones(len(pref_idx))
                B = sp.coo_matrix((data, (u_idx.values, a_idx.values)),
                                  shape=(N, len(p_map))).tocsr()
                try:
                    geo = TruncatedSVD(n_components=2, random_state=9).fit_transform(B)
                except Exception:
                    pass
            # mobile money overlay
            if mobile_money is not None and len(mobile_money) > 0:
                mm_user = self._col(mobile_money, ['caller_id', 'sender_msisdn', 'phone_number'])
                mm_amt  = self._col(mobile_money, ['amount'])
                if mm_user and mm_amt:
                    mm = mobile_money.copy()
                    mm['_a'] = pd.to_numeric(mm[mm_amt], errors='coerce').fillna(0.0)
                    tot = mm.groupby(mm_user)['_a'].apply(lambda x: np.log1p(x.sum()))
                    for k, v in tot.items():
                        if k in p2i:
                            mm_flag[p2i[k]] = 1.0
                            mm_log_tot[p2i[k]] = v
            put('geo_mp2v_1', geo[:, 0])
            put('geo_mp2v_2', geo[:, 1])
            put('has_mobile_money', mm_flag)
            put('mm_log_total',     mm_log_tot)
        except Exception:
            put('geo_mp2v_1', np.zeros(N)); put('geo_mp2v_2', np.zeros(N))
            put('has_mobile_money', np.zeros(N)); put('mm_log_total', np.zeros(N))

        return feat.fillna(0.0)
