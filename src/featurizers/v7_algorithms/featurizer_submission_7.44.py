"""
featurizer_submission_7.44.py
Feature 44: SimRank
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
        return 'g44_simrank'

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
        # -------- 8. k-Core Decomposition and Coreness --------
        # Largest k such that v belongs to the k-core (Batagelj-Zaversnik).
        # Peripheral / low-coreness nodes correlate with social isolation.
        try:
            core = np.zeros(N, dtype=int)
            if A_bin.nnz > 0:
                deg = deg_bin.astype(int).copy()
                removed = np.zeros(N, dtype=bool)
                order = np.argsort(deg)
                pos = np.empty_like(order); pos[order] = np.arange(N)
                for v in order:
                    if removed[v]: continue
                    core[v] = deg[v]
                    removed[v] = True
                    start, end = A_bin.indptr[v], A_bin.indptr[v+1]
                    for u in A_bin.indices[start:end]:
                        if not removed[u] and deg[u] > deg[v]:
                            deg[u] -= 1
            put('coreness', core)
        except Exception:
            put('coreness', np.zeros(N))

        # -------- 44. SimRank --------
        # s(a,b) = (C/|I(a)||I(b)|) Σ Σ s(I_i(a), I_j(b)); s(a,a)=1.
        # We return each node's mean SimRank to peripheral seeds — a
        # structural similarity-to-periphery score.
        try:
            sr_mean = np.zeros(N)
            if N <= 1500 and A_bin.nnz > 0:
                C_sr = 0.6
                n_iter = 5
                d_in = np.maximum(deg_bin, 1)
                P_in = (A_bin / d_in).toarray()           # column-normalised
                S = np.eye(N)
                for _ in range(n_iter):
                    S = C_sr * (P_in.T @ S @ P_in)
                    np.fill_diagonal(S, 1.0)
                seed_mask = (core <= np.quantile(core, 0.10))
                if seed_mask.sum() > 0:
                    sr_mean = S[:, seed_mask].mean(axis=1)
            put('simrank_to_periphery', sr_mean)
        except Exception:
            put('simrank_to_periphery', np.zeros(N))

        # =====================================================================
        # PART IX  —  INFLUENCE AND DIFFUSION
        # =====================================================================

        return feat.fillna(0.0)
