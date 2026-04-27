"""
featurizer_submission_7.51.py
Feature 51: CDR Reciprocity & Response-Time Features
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
        return 'g51_cdr_reciprocity_response_time_features'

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

        # -------- 51. CDR Reciprocity & Response-Time Features --------
        # For each contacted pair, compute median time between an
        # outgoing call and the reciprocal callback. Long medians or
        # few callbacks correlate with airtime-constrained users.
        try:
            resp_med  = np.zeros(N); conv_mean = np.zeros(N); call_sms_r = np.zeros(N)
            if dt_col:
                ev = cdr_calls[[caller_col, recipient_col, '_dt']].dropna().sort_values('_dt')
                ev_r = ev.merge(ev,
                                left_on=[caller_col, recipient_col],
                                right_on=[recipient_col, caller_col],
                                suffixes=('', '_r'))
                ev_r = ev_r[ev_r['_dt_r'] > ev_r['_dt']]
                ev_r['_gap'] = (ev_r['_dt_r'] - ev_r['_dt']).dt.total_seconds()
                med = ev_r.groupby(caller_col)['_gap'].median()
                for k, v in med.items():
                    if k in p2i: resp_med[p2i[k]] = v
                if dur_col:
                    conv = cdr_calls.groupby(caller_col)[dur_col].mean()
                    for k, v in conv.items():
                        if k in p2i: conv_mean[p2i[k]] = v
                if type_col:
                    n_call = cdr_calls.groupby(caller_col).size()
                    n_sms  = cdr_text.groupby(caller_col).size() if len(cdr_text) else pd.Series(dtype=float)
                    for p in phones:
                        if p not in p2i: continue
                        nc = n_call.get(p, 0); ns_ = n_sms.get(p, 0)
                        call_sms_r[p2i[p]] = nc / (nc + ns_ + 1e-9)
            put('response_time_median', np.log1p(resp_med))
            put('conversation_length_mean', conv_mean)
            put('call_vs_sms_ratio', call_sms_r)
        except Exception:
            put('response_time_median', np.zeros(N))
            put('conversation_length_mean', np.zeros(N))
            put('call_vs_sms_ratio', np.zeros(N))

        return feat.fillna(0.0)
