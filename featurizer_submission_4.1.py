
#------ YOUR FEATURIZER HERE ----------
# Approach: Spectral Graph Embeddings (k=16 Laplacian eigenvectors) + Mobile Money
#
# The k smallest non-trivial eigenvectors of the normalized Laplacian encode
# community structure at increasing resolution — households, neighborhoods, districts.
# Nodes in the same community get similar embedding values.
# On real data, community membership correlates with household wealth.
#
# Pure scipy — no PyTorch needed. Trains on-the-fly from input CDR data.
# Tuned: k=16 gave the best ΔR² on synthetic data (+0.00086), the only graph
# approach that did not hurt the baseline.
#
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as sla


class Featurizer:

    def name(self):
        return 'graph_mm_v4.1'

    def featurize(
        self,
        cdr=None,
        mobile_money=None,
        mobile_data=None,
        recharges=None,
        antennas=None,
        shapefiles=None
    ):
        results = []

        spec = self._spectral(cdr, k=16)
        if spec is not None:
            results.append(spec)

        mm = self._mobile_money(cdr, mobile_money)
        if mm is not None:
            results.append(mm)

        all_phones = self._all_phones(cdr)
        out = pd.DataFrame(index=all_phones)
        out.index.name = 'phone_number'
        for df in results:
            out = out.join(df, how='left')
        return out.fillna(0.0)

    # ── Spectral embeddings ─────────────────────────────────────────────────
    def _spectral(self, cdr, k=16):
        if cdr is None or len(cdr) == 0:
            return None
        caller_col    = self._col(cdr, ['caller_msisdn', 'caller_id', 'phone_number'])
        recipient_col = self._col(cdr, ['recipient_msisdn', 'recipient_id', 'callee_msisdn'])
        if not caller_col or not recipient_col:
            return None

        phones = pd.Index(
            pd.concat([cdr[caller_col], cdr[recipient_col]]).dropna().unique()
        )
        p2i = {p: i for i, p in enumerate(phones)}
        N   = len(phones)
        if N < k + 2:
            return None

        ep  = cdr[[caller_col, recipient_col]].dropna().drop_duplicates()
        si  = np.array([p2i[p] for p in ep[caller_col]  if p in p2i])
        di  = np.array([p2i[p] for p in ep[recipient_col] if p in p2i])
        sa  = np.concatenate([si, di]); da = np.concatenate([di, si])
        A   = sp.coo_matrix((np.ones(len(sa)), (sa, da)), shape=(N, N)).tocsr()
        A.data = np.ones_like(A.data)

        deg = np.maximum(np.array(A.sum(axis=1)).flatten(), 1)
        Ds  = sp.diags(deg ** -0.5)
        L   = sp.eye(N) - Ds @ A @ Ds

        try:
            ev, ec = sla.eigsh(L, k=k + 1, which='SM', tol=1e-5, maxiter=5000)
        except Exception:
            return None

        ec = ec[:, np.argsort(ev)][:, 1:]
        df = pd.DataFrame(ec, index=phones,
                          columns=[f'spec_emb_{i}' for i in range(k)])
        df.index.name = 'phone_number'
        df['spec_in_graph'] = 1.0
        return df

    # ── Mobile money features ───────────────────────────────────────────────
    def _mobile_money(self, cdr, mobile_money):
        if mobile_money is None or len(mobile_money) == 0:
            return None
        sender_col = self._col(mobile_money,
                               ['sender_msisdn', 'caller_id', 'phone_number'])
        amt_col    = self._col(mobile_money, ['amount'])
        if not sender_col or not amt_col:
            return None

        mm = mobile_money.copy()
        mm['_amt'] = pd.to_numeric(mm[amt_col], errors='coerce').fillna(0)

        stats = mm.groupby(sender_col)['_amt'].agg(
            _n='count', _total='sum', _mean='mean'
        ).rename_axis('phone_number')

        ts_col = self._col(mm, ['timestamp', 'datetime', 'date'])
        if ts_col:
            try:
                n_days = mm.groupby(sender_col)[ts_col].apply(
                    lambda x: pd.to_datetime(x).dt.date.nunique()
                ).rename_axis('phone_number')
                stats = stats.join(n_days.rename('_n_days'), how='left').fillna(0)
            except Exception:
                stats['_n_days'] = 0
        else:
            stats['_n_days'] = 0

        recv_col = self._col(mobile_money,
                             ['recipient_id', 'receiver_id', 'recipient_msisdn'])
        if recv_col:
            recv = mobile_money.groupby(recv_col)[amt_col].apply(
                lambda x: pd.to_numeric(x, errors='coerce').fillna(0).sum()
            ).rename_axis('phone_number')
            stats = stats.join(recv.rename('_recv'), how='outer').fillna(0)
        else:
            stats['_recv'] = 0

        out = pd.DataFrame(index=stats.index)
        out['mm_log_total']     = np.log1p(stats['_total'])
        out['mm_log_recv']      = np.log1p(stats['_recv'])
        out['mm_log_n_txn']     = np.log1p(stats['_n'])
        out['mm_log_avg']       = np.log1p(stats['_mean'])
        out['mm_log_n_days']    = np.log1p(stats['_n_days'])
        out['has_mobile_money'] = 1.0
        out.index.name = 'phone_number'
        return out

    # ── Helpers ─────────────────────────────────────────────────────────────
    def _all_phones(self, cdr):
        if cdr is None:
            return pd.Index([])
        caller_col    = self._col(cdr, ['caller_msisdn', 'caller_id', 'phone_number'])
        recipient_col = self._col(cdr, ['recipient_msisdn', 'recipient_id', 'callee_msisdn'])
        parts = []
        if caller_col:    parts.append(cdr[caller_col].dropna())
        if recipient_col: parts.append(cdr[recipient_col].dropna())
        return pd.Index(pd.concat(parts).unique()) if parts else pd.Index([])

    def _col(self, df, candidates):
        for c in candidates:
            if df is not None and c in df.columns:
                return c
        return None
