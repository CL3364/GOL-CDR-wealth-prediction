"""
featurizer_submission_7.9.py
Feature 9: Harmonic Centrality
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
        return 'g09_harmonic_centrality'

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

        # -------- 9. Harmonic Centrality --------
        # C_H(v) = Σ_{u≠v} 1/d(v,u). Gracefully handles disconnected
        # components; ideal for real CDR graphs that tend to have
        # many small components.
        try:
            harm = np.zeros(N)
            if N <= SMALL:
                D = shortest_path(A_bin, directed=False, unweighted=True)
                with np.errstate(divide='ignore'):
                    inv = np.where(D > 0, 1.0 / D, 0.0)
                harm = inv.sum(axis=1)
            elif N <= MED:
                src = np.random.default_rng(2).choice(N, size=min(256, N), replace=False)
                D = shortest_path(A_bin, directed=False, unweighted=True, indices=src)
                with np.errstate(divide='ignore'):
                    inv = np.where(D > 0, 1.0 / D, 0.0)
                harm = inv.sum(axis=0) * (N / len(src))
            put('harmonic_centrality', harm)
        except Exception:
            put('harmonic_centrality', np.zeros(N))

        return feat.fillna(0.0)
