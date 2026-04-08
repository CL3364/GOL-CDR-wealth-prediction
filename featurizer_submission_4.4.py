
#------ YOUR FEATURIZER HERE ----------
# Approach: All graph approaches combined (Spectral + Propagation + Structural)
#
# Hypothesis: each approach captures a different, complementary aspect of
# the social network — and combining them might give the strongest signal
# on real data even if individual approaches show near-zero ΔR² on synthetic.
#
#   Spectral k=8    — community membership (reduced to k=8 to limit noise)
#   H1 propagation  — 1-hop neighbor CDR averages (immediate social context)
#   Structural      — individual network position (PageRank, clustering, entropy)
#
# All scipy-only, no PyTorch. Deterministic.
#
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from sklearn.preprocessing import StandardScaler


def _pagerank(A, alpha=0.85, max_iter=200, tol=1e-6):
    N = A.shape[0]
    deg = np.where(np.array(A.sum(axis=1)).flatten() > 0,
                   np.array(A.sum(axis=1)).flatten(), 1)
    M = (alpha * sp.diags(1.0 / deg) @ A).T
    r = np.ones(N) / N
    for _ in range(max_iter):
        r_new = M @ r + (1.0 - alpha) / N
        r_new /= r_new.sum()
        if np.abs(r_new - r).max() < tol:
            break
        r = r_new
    return r


class Featurizer:

    def name(self):
        return 'graph_combined_v4.4'

    def featurize(
        self,
        cdr=None,
        mobile_money=None,
        mobile_data=None,
        recharges=None,
        antennas=None,
        shapefiles=None
    ):
        if cdr is None or len(cdr) == 0:
            return pd.DataFrame()

        caller_col    = self._col(cdr, ['caller_msisdn', 'caller_id', 'phone_number'])
        recipient_col = self._col(cdr, ['recipient_msisdn', 'recipient_id', 'callee_msisdn'])
        if not caller_col or not recipient_col:
            return pd.DataFrame()

        cdr = cdr.copy()
        for c in ['duration', 'international']:
            real_c = self._col(cdr, [c])
            if real_c:
                cdr[real_c] = pd.to_numeric(cdr[real_c], errors='coerce').fillna(0)

        phones = pd.Index(
            pd.concat([cdr[caller_col], cdr[recipient_col]]).dropna().unique()
        )
        p2i = {p: i for i, p in enumerate(phones)}
        N   = len(phones)

        # ── Build adjacency ─────────────────────────────────────────────────
        ep  = cdr[[caller_col, recipient_col]].dropna().drop_duplicates()
        si  = np.array([p2i[p] for p in ep[caller_col]  if p in p2i])
        di  = np.array([p2i[p] for p in ep[recipient_col] if p in p2i])
        sa  = np.concatenate([si, di]); da = np.concatenate([di, si])
        A   = sp.coo_matrix((np.ones(len(sa)), (sa, da)), shape=(N, N)).tocsr()
        A.data = np.ones_like(A.data)

        # ── Node feature matrix ─────────────────────────────────────────────
        ns = pd.DataFrame(index=phones); ns.index.name = 'phone'
        out_df = cdr.groupby(caller_col).agg(
            call_count=(caller_col, 'count')
        ).rename_axis('phone')
        dur_col = self._col(cdr, ['duration'])
        if dur_col:
            dur_stats = cdr.groupby(caller_col)[dur_col].agg(
                total_dur='sum', avg_dur='mean'
            ).rename_axis('phone')
            out_df = out_df.join(dur_stats)
        in_deg = cdr.groupby(recipient_col).size().rename('in_degree').rename_axis('phone')
        n_uni  = cdr.groupby(caller_col)[recipient_col].nunique().rename('n_unique').rename_axis('phone')
        ant_col = self._col(cdr, ['caller_antenna_id', 'antenna_id', 'site_id'])
        ant_div = cdr.groupby(caller_col)[ant_col].nunique().rename('ant_div').rename_axis('phone') \
                  if ant_col else pd.Series(0, index=phones.rename('phone'))
        mm_phones = set()
        if mobile_money is not None:
            for c in ('sender_msisdn', 'caller_id'):
                if c in mobile_money.columns:
                    mm_phones.update(mobile_money[c].dropna().unique())

        ns = ns.join(out_df).join(in_deg).join(n_uni).join(ant_div).fillna(0)
        ns['out_degree'] = ns['call_count']
        ns['degree']     = ns.get('in_degree', ns['out_degree']) + ns['out_degree']
        ns['has_mm']     = ns.index.isin(mm_phones).astype(float)

        feat_cols = [c for c in ns.columns]
        H0 = StandardScaler().fit_transform(ns[feat_cols].values.astype(float))

        # Normalized adjacency (with self-loops)
        A_sl = A + sp.eye(N)
        dg   = np.array(A_sl.sum(axis=1)).flatten()
        Ds   = sp.diags(dg ** -0.5)
        An   = Ds @ A_sl @ Ds

        # ── 1. Spectral embeddings (k=8) ────────────────────────────────────
        spec_df = None
        if N >= 10:
            deg_ns = np.maximum(np.array(A.sum(axis=1)).flatten(), 1)
            Ds_ns  = sp.diags(deg_ns ** -0.5)
            L      = sp.eye(N) - Ds_ns @ A @ Ds_ns
            try:
                ev, ec = sla.eigsh(L, k=9, which='SM', tol=1e-5, maxiter=3000)
                ec = ec[:, np.argsort(ev)][:, 1:]   # drop trivial, keep 8
                spec_df = pd.DataFrame(
                    ec, index=phones,
                    columns=[f'spec_{i}' for i in range(8)]
                )
                spec_df.index.name = 'phone_number'
            except Exception:
                pass

        # ── 2. 1-hop feature propagation (H1 only — less noise than H2) ─────
        H1 = An @ H0
        prop_df = pd.DataFrame(
            H1, index=phones,
            columns=[f'h1_{c}' for c in feat_cols]
        )
        prop_df.index.name = 'phone_number'

        # ── 3. Key structural features ───────────────────────────────────────
        pr_vals = _pagerank(A)
        deg_arr = np.array(A.sum(axis=1)).flatten()
        in_d    = np.array(sp.coo_matrix(
            (np.ones(len(di)), (di, si)), shape=(N, N)).tocsr().sum(axis=1)).flatten()
        in_out  = np.where(deg_arr > 0, in_d / deg_arr, 0.0)

        def _entropy(g):
            c = g[recipient_col].value_counts(); p = c / c.sum()
            return float(-(p * np.log(p + 1e-10)).sum())
        call_ent = cdr.groupby(caller_col).apply(_entropy).rename_axis('phone')
        ns = ns.join(call_ent.rename('call_entropy')).fillna(0)

        struct_df = pd.DataFrame({
            's_log_pr':      np.log1p(pr_vals * 1000),
            's_in_out_asym': in_out,
            's_log_degree':  np.log1p(deg_arr),
            's_entropy':     ns['call_entropy'].values,
            's_in_graph':    1.0,
        }, index=phones)
        struct_df.index.name = 'phone_number'

        # ── Combine ─────────────────────────────────────────────────────────
        out = struct_df.join(prop_df, how='left')
        if spec_df is not None:
            out = out.join(spec_df, how='left')

        # ── Mobile money direct features ─────────────────────────────────────
        mm_df = self._mobile_money(mobile_money)
        if mm_df is not None:
            out = out.join(mm_df, how='left')

        return out.fillna(0.0)

    def _mobile_money(self, mobile_money):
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
        out = pd.DataFrame(index=stats.index)
        out['mm_log_total']     = np.log1p(stats['_total'])
        out['mm_log_n_txn']     = np.log1p(stats['_n'])
        out['mm_log_avg']       = np.log1p(stats['_mean'])
        out['has_mobile_money'] = 1.0
        out.index.name = 'phone_number'
        return out

    def _col(self, df, candidates):
        for c in candidates:
            if df is not None and c in df.columns:
                return c
        return None
