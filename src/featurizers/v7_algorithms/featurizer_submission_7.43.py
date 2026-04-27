"""
featurizer_submission_7.43.py
Feature 43: Common Neighbors, Jaccard, Adamic-Adar, Resource Allocation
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
        return 'g43_common_neighbors_jaccard_adamic_adar_res'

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

        # -------- 43. Common Neighbors, Jaccard, Adamic-Adar, Resource Allocation --------
        # Ego-aggregated neighborhood-overlap scores. High CN / Jaccard ⇒
        # dense kin-cluster (low-income proxy); low ⇒ brokering position.
        # AA and RA down-weight popular shared neighbors.
        try:
            cn_sum = np.zeros(N); jac_mean = np.zeros(N); aa_sum = np.zeros(N); ra_sum = np.zeros(N)
            if N <= 100000 and A_bin.nnz > 0:
                CN = A_bin @ A_bin            # shared neighbors count
                cn_sum = np.array(CN.multiply(A_bin).sum(axis=1)).flatten()
                # Jaccard: |N(u) ∩ N(v)| / |N(u) ∪ N(v)|
                deg_col = deg_bin.reshape(-1, 1)
                # sum over each edge of the Jaccard score, then avg per node
                rows, cols = A_bin.nonzero()
                num = np.array(CN[rows, cols]).flatten()
                den = deg_bin[rows] + deg_bin[cols] - num + 1e-12
                jac_edge = num / den
                jac_mean = np.bincount(rows, weights=jac_edge, minlength=N) / np.maximum(deg_bin, 1)
                # Adamic-Adar & Resource Allocation
                d_log_inv = np.where(deg_bin > 1, 1.0 / np.log(deg_bin + 1e-9), 0.0)
                d_inv     = np.where(deg_bin > 0, 1.0 / deg_bin, 0.0)
                aa_mat = A_bin @ sp.diags(d_log_inv) @ A_bin
                ra_mat = A_bin @ sp.diags(d_inv)     @ A_bin
                aa_sum = np.array(aa_mat.multiply(A_bin).sum(axis=1)).flatten()
                ra_sum = np.array(ra_mat.multiply(A_bin).sum(axis=1)).flatten()
            put('common_neighbors_sum', cn_sum)
            put('jaccard_mean',         jac_mean)
            put('adamic_adar_sum',      aa_sum)
            put('resource_allocation',  ra_sum)
        except Exception:
            put('common_neighbors_sum', np.zeros(N))
            put('jaccard_mean',         np.zeros(N))
            put('adamic_adar_sum',      np.zeros(N))
            put('resource_allocation',  np.zeros(N))

        return feat.fillna(0.0)
