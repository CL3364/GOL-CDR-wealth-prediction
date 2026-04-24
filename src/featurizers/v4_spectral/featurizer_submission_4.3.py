
#------ YOUR FEATURIZER HERE ----------
# Approach: Structural Graph Features (PageRank + Clustering + Behavioral stats)
#
# These features capture an individual's POSITION in the social network without
# any learning. Each metric encodes a different wealth-relevant signal:
#
#   PageRank       — being connected to well-connected people (eigenvector centrality).
#                    A market trader or agent has high PageRank; an isolated
#                    subsistence farmer has low PageRank.
#
#   Clustering coef — what fraction of your contacts also know each other.
#                    Low = bridge between communities (merchant/agent role).
#                    High = tight local cluster (village, household).
#
#   Call entropy   — how evenly distributed calls are across contacts.
#                    Uniform = diverse social network. Concentrated = few strong ties.
#
#   Antenna diversity — unique locations called from. Mobility proxy for wealth.
#
#   In/out asymmetry — are you called more than you call? Popular nodes (bosses,
#                    agents, merchants) have high in_degree / total_degree.
#
# Pure scipy + networkx. No PyTorch. Runs on-the-fly on eval server.
#
import numpy as np
import pandas as pd
import scipy.sparse as sp


def _pagerank_sparse(A, alpha=0.85, max_iter=200, tol=1e-6):
    """Power-iteration PageRank on a scipy sparse adjacency matrix."""
    N   = A.shape[0]
    deg = np.array(A.sum(axis=1)).flatten()
    deg = np.where(deg > 0, deg, 1)
    D_inv = sp.diags(1.0 / deg)
    M     = (alpha * D_inv @ A).T   # column-stochastic transition (sparse)
    r     = np.ones(N) / N
    for _ in range(max_iter):
        r_new = M @ r + (1.0 - alpha) / N
        r_new /= r_new.sum()
        if np.abs(r_new - r).max() < tol:
            break
        r = r_new
    return r


def _clustering_sparse(A):
    """Clustering coefficient for each node using sparse matrix ops."""
    # cc_i = triangles_i / (d_i * (d_i - 1))
    # triangles_i = (A^3)[i,i] / 2  (A is symmetric, binary)
    A2         = A @ A
    A3_diag    = np.array(A.multiply(A2.T).sum(axis=1)).flatten()
    deg        = np.array(A.sum(axis=1)).flatten()
    with np.errstate(divide='ignore', invalid='ignore'):
        cc = np.where(deg > 1, A3_diag / (deg * (deg - 1)), 0.0)
    return cc


class Featurizer:

    def name(self):
        return 'graph_structural_v4.3'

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
        dur_col  = self._col(cdr, ['duration'])
        intl_col = self._col(cdr, ['international'])
        ant_col  = self._col(cdr, ['caller_antenna_id', 'antenna_id', 'site_id'])
        if dur_col:
            cdr[dur_col] = pd.to_numeric(cdr[dur_col], errors='coerce').fillna(0)
        if intl_col:
            cdr[intl_col] = pd.to_numeric(cdr[intl_col], errors='coerce').fillna(0)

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

        deg_arr = np.array(A.sum(axis=1)).flatten()
        in_deg  = np.array(
            sp.coo_matrix((np.ones(len(di)), (di, si)), shape=(N, N)).tocsr()
            .sum(axis=1)
        ).flatten()
        out_deg = np.array(
            sp.coo_matrix((np.ones(len(si)), (si, di)), shape=(N, N)).tocsr()
            .sum(axis=1)
        ).flatten()

        # ── Graph metrics ───────────────────────────────────────────────────
        pr_vals = _pagerank_sparse(A)
        cc_vals = _clustering_sparse(A)

        # ── Behavioral per-node stats ───────────────────────────────────────
        n_unique = cdr.groupby(caller_col)[recipient_col].nunique().rename_axis('phone')
        ns = pd.DataFrame(index=phones); ns.index.name = 'phone'
        ns = ns.join(n_unique.rename('n_unique')).fillna(0)

        if dur_col:
            dur_sum = cdr.groupby(caller_col)[dur_col].sum().rename_axis('phone')
            ns = ns.join(dur_sum.rename('total_dur')).fillna(0)
        else:
            ns['total_dur'] = 0.0

        if ant_col:
            ant_div = cdr.groupby(caller_col)[ant_col].nunique().rename_axis('phone')
            ns = ns.join(ant_div.rename('ant_div')).fillna(0)
        else:
            ns['ant_div'] = 0.0

        if intl_col:
            intl_any = (cdr.groupby(caller_col)[intl_col].max() > 0).astype(float).rename_axis('phone')
            ns = ns.join(intl_any.rename('has_intl')).fillna(0)
        else:
            ns['has_intl'] = 0.0

        # Call entropy: how evenly distributed are outgoing calls?
        def _entropy(g):
            c = g[recipient_col].value_counts(); p = c / c.sum()
            return float(-(p * np.log(p + 1e-10)).sum())
        call_entropy = cdr.groupby(caller_col).apply(_entropy).rename_axis('phone')
        ns = ns.join(call_entropy.rename('call_entropy')).fillna(0)

        # In/out asymmetry: fraction of total activity that is incoming
        in_out_asym = np.where(deg_arr > 0, in_deg / deg_arr, 0.0)

        # Mobile money flag
        mm_phones = set()
        if mobile_money is not None:
            for c in ('sender_msisdn', 'caller_id'):
                if c in mobile_money.columns:
                    mm_phones.update(mobile_money[c].dropna().unique())

        # ── Assemble feature DataFrame ───────────────────────────────────────
        feat = pd.DataFrame({
            's_log_pagerank':    np.log1p(pr_vals * 1000),
            's_clustering':      cc_vals,
            's_in_out_asym':     in_out_asym,
            's_log_degree':      np.log1p(deg_arr),
            's_log_in_degree':   np.log1p(in_deg),
            's_log_n_unique':    np.log1p(ns['n_unique'].values),
            's_log_duration':    np.log1p(ns['total_dur'].values),
            's_log_ant_div':     np.log1p(ns['ant_div'].values),
            's_has_intl':        ns['has_intl'].values,
            's_call_entropy':    ns['call_entropy'].values,
            's_has_mm':          np.array([1.0 if p in mm_phones else 0.0
                                           for p in phones]),
            's_in_graph':        1.0,
        }, index=phones)
        feat.index.name = 'phone_number'

        # ── Mobile money direct features ─────────────────────────────────────
        mm_df = self._mobile_money(mobile_money)
        if mm_df is not None:
            feat = feat.join(mm_df, how='left')

        return feat.fillna(0.0)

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
            _n='count', _total='sum', _mean='mean', _max='max'
        ).rename_axis('phone_number')
        out = pd.DataFrame(index=stats.index)
        out['mm_log_total']       = np.log1p(stats['_total'])
        out['mm_log_n_txn']       = np.log1p(stats['_n'])
        out['mm_log_avg']         = np.log1p(stats['_mean'])
        out['mm_large_pay_ratio'] = np.log1p(stats['_max']) / (np.log1p(stats['_mean']) + 1e-9)
        out['has_mobile_money']   = 1.0
        out.index.name = 'phone_number'
        return out

    def _col(self, df, candidates):
        for c in candidates:
            if df is not None and c in df.columns:
                return c
        return None
