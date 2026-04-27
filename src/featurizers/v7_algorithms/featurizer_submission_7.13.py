"""
featurizer_submission_7.13.py
Feature 13: Graphlet Degree Vector / Motif Counts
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
        return 'g13_graphlet_degree_vector_motif_counts'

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

        # -------- 13. Graphlet Degree Vector / Motif Counts --------
        # For each node count appearances in 4-node orbits:
        # triangles (G3), 3-paths (G4), 4-stars (G7), 4-cliques (G14).
        # These are cheap proxies for the 73-orbit GDV.
        try:
            g_tri = np.zeros(N); g_path4 = np.zeros(N); g_star4 = np.zeros(N); g_clq4 = np.zeros(N)
            if N <= 50000 and A_bin.nnz > 0:
                A2 = A_bin @ A_bin
                g_tri = np.array(A_bin.multiply(A2).sum(axis=1)).flatten() / 2.0
                # 4-stars: choose 3 neighbors out of d: C(d,3)
                d = deg_bin
                g_star4 = d * (d - 1) * (d - 2) / 6.0
                # 3-paths centred on v: Σ_{u∈N(v)} (d(u) - 1)
                g_path4 = A_bin @ np.maximum(d - 1, 0) - d   # subtract triangle double-count proxy
                # 4-cliques: each v in a 4-clique contributes triangle on neighbors
                A_bin_dense_ok = N <= 4000
                if A_bin_dense_ok:
                    Adens = A_bin.toarray()
                    for v in range(N):
                        nbrs = np.where(Adens[v] > 0)[0]
                        if len(nbrs) < 3: continue
                        sub = Adens[np.ix_(nbrs, nbrs)]
                        # number of triangles among neighbors of v = #4-cliques through v
                        g_clq4[v] = (sub @ sub * sub).sum() / 6.0
            put('gdv_triangle', g_tri)
            put('gdv_path4',    np.maximum(g_path4, 0.0))
            put('gdv_star4',    g_star4)
            put('gdv_clique4',  g_clq4)
        except Exception:
            put('gdv_triangle', np.zeros(N)); put('gdv_path4', np.zeros(N))
            put('gdv_star4', np.zeros(N));    put('gdv_clique4', np.zeros(N))

        return feat.fillna(0.0)
