"""
featurizer_submission_7.50.py
Feature 50: Mobility-Derived Features (radius of gyration)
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
        return 'g50_mobility_derived_features_radius_of_gyra'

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

        # -------- 50. Mobility-Derived Features (radius of gyration) --------
        # r_g = sqrt( <|r_i − <r>|^2> ) over antenna positions visited.
        # Location entropy summarises mobility diversity.
        try:
            log_rog = np.zeros(N); loc_ent = np.zeros(N); n_loc = np.zeros(N)
            if ant_col and antennas is not None and len(antennas) > 0:
                aid = self._col(antennas, ['antenna_id'])
                lat = self._col(antennas, ['latitude', 'lat'])
                lon = self._col(antennas, ['longitude', 'lon', 'lng'])
                if aid and lat and lon:
                    ant_map = antennas.set_index(aid)[[lat, lon]].dropna().to_dict('index')
                    sub = cdr[[caller_col, ant_col]].dropna()
                    for p, g in sub.groupby(caller_col):
                        i = p2i.get(p)
                        if i is None: continue
                        coords = np.array([[ant_map[a][lat], ant_map[a][lon]]
                                           for a in g[ant_col] if a in ant_map])
                        if len(coords) < 2: continue
                        mean = coords.mean(axis=0)
                        km_lat = (coords[:, 0] - mean[0]) * 111.0
                        km_lon = (coords[:, 1] - mean[1]) * 110.0
                        log_rog[i] = np.log1p(np.sqrt((km_lat**2 + km_lon**2).mean()))
                        vc = pd.Series(g[ant_col]).value_counts(normalize=True).values
                        loc_ent[i] = -np.sum(vc * np.log(vc + 1e-12))
                        n_loc[i]   = g[ant_col].nunique()
            put('log_radius_of_gyration', log_rog)
            put('location_entropy',        loc_ent)
            put('log_n_unique_locs',       np.log1p(n_loc))
        except Exception:
            put('log_radius_of_gyration', np.zeros(N))
            put('location_entropy',        np.zeros(N))
            put('log_n_unique_locs',       np.zeros(N))

        return feat.fillna(0.0)
