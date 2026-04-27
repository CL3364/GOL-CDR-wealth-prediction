"""
featurizer_submission_7.26.py
Feature 26: Heat Kernel and Heat Kernel Signatures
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
        return 'g26_heat_kernel_and_heat_kernel_signatures'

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

        # -------- 26. Heat Kernel and Heat Kernel Signatures --------
        # H_t(v,v) = (e^{-tL})_{vv}. Multiscale local geometry descriptor.
        # Three time scales chosen to probe small/medium/large neighborhoods.
        try:
            hks = np.zeros((N, 3))
            if N <= SMALL and A_sym.nnz > 0:
                L = (sp.diags(deg_w) - A_sym).astype(float)
                lam_max = float(eigsh(L, k=1, which='LA', return_eigenvectors=False)[0])
                L_n = L / max(lam_max, 1e-6)
                for j, t in enumerate([0.5, 1.0, 3.0]):
                    Et = expm_multiply(-t * L_n, np.eye(N))
                    hks[:, j] = np.diag(Et)
            for j in range(3):
                put(f'hks_t{j+1}', hks[:, j])
        except Exception:
            for j in range(3): put(f'hks_t{j+1}', np.zeros(N))

        # =====================================================================
        # PART V  —  RANDOM WALKS AND NODE EMBEDDINGS
        # =====================================================================

        # ---- shared walk machinery --------------------------------------
        def generate_walks(num_walks=10, walk_len=20, p=1.0, q=1.0, seed=17):
            """Unweighted random walks on A_bin; if p=q=1 this is DeepWalk."""
            rng = np.random.default_rng(seed)
            walks = []
            indptr, indices = A_bin.indptr, A_bin.indices
            for start in range(N):
                if indptr[start] == indptr[start+1]:
                    continue
                for _ in range(num_walks):
                    walk = [start]
                    for _ in range(walk_len - 1):
                        cur = walk[-1]
                        nbrs = indices[indptr[cur]:indptr[cur+1]]
                        if len(nbrs) == 0: break
                        if len(walk) >= 2 and (p != 1.0 or q != 1.0):
                            prev = walk[-2]
                            prev_nbrs = set(indices[indptr[prev]:indptr[prev+1]])
                            probs = np.array([
                                1.0/p if u == prev else (1.0 if u in prev_nbrs else 1.0/q)
                                for u in nbrs], dtype=float)
                            probs /= probs.sum()
                            nxt = rng.choice(nbrs, p=probs)
                        else:
                            nxt = rng.choice(nbrs)
                        walk.append(int(nxt))
                    walks.append(walk)
            return walks

        def co_occurrence_svd(walks, window=5, dim=4):
            """Build co-occurrence matrix then SVD -> node embedding."""
            rows, cols, vals = [], [], []
            for w in walks:
                L = len(w)
                for i, wi in enumerate(w):
                    lo, hi = max(0, i - window), min(L, i + window + 1)
                    for j in range(lo, hi):
                        if j == i: continue
                        rows.append(wi); cols.append(w[j]); vals.append(1.0)
            if not rows:
                return np.zeros((N, dim))
            C = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
            C = C + C.T
            # PPMI-ish: log(1 + count)
            C = C.log1p()
            try:
                svd = TruncatedSVD(n_components=dim, random_state=0)
                return svd.fit_transform(C)
            except Exception:
                return np.zeros((N, dim))

        return feat.fillna(0.0)
