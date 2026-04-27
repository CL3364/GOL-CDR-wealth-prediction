"""
featurizer_submission_7.42.py
Feature 42: (Normalized) Mutual Information with geography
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
        return 'g42_normalized_mutual_information_with_geogr'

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

        # (prereq for later features) louvain community id
        louvain_id = np.zeros(N, dtype=int)
        try:
            if N >= 8 and A_sym.nnz > 0:
                K = min(8, max(2, N // 32))
                L_pre = sp.diags(deg_w) - A_sym
                try:
                    vals, vecs = eigsh(L_pre.astype(float), k=K, which='SM', sigma=0, maxiter=400)
                except Exception:
                    vals, vecs = eigsh(L_pre.astype(float) + 1e-6 * sp.eye(N), k=K, which='SM', maxiter=400)
                louvain_id = KMeans(n_clusters=K, n_init=3, random_state=0).fit_predict(vecs)
        except Exception:
            louvain_id = np.zeros(N, dtype=int)

        # -------- 42. (Normalized) Mutual Information with geography --------
        # Per-node NMI between Louvain label and administrative prefecture:
        # does a user's prefecture reveal their community? Values are
        # identical within a community, but differ across — a per-node
        # homophily strength signal.
        try:
            nmi_arr = np.zeros(N)
            if prefecture_col:
                ug = cdr.groupby(caller_col)[prefecture_col].agg(lambda x: x.mode().iat[0] if len(x) else '')
                u_pref = ug.to_dict()
                prefs = np.array([u_pref.get(p, '') for p in phones])
                # community-level NMI proxy: per-node mode purity
                for cid in np.unique(louvain_id):
                    mask = (louvain_id == cid)
                    if mask.sum() == 0: continue
                    p_in = prefs[mask]
                    vc = pd.Series(p_in).value_counts(normalize=True).values
                    H  = -np.sum(vc * np.log(vc + 1e-12))
                    nmi_arr[mask] = 1.0 / (1.0 + H)   # higher = more prefecture-pure
            put('community_geo_purity', nmi_arr)
        except Exception:
            put('community_geo_purity', np.zeros(N))

        # =====================================================================
        # PART VIII  —  LINK PREDICTION AND SIMILARITY
        # =====================================================================

        return feat.fillna(0.0)
