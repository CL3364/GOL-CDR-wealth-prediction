
# ------ 2-Layer GAT Wealth Featurizer (featurizer_submission_6.2.py) --------
#
# Architecture: 2-layer Graph Attention Network
#   (Velickovic, Cucurucco, Casanova, Romero, Lio, Bengio -- ICLR 2018
#    "Graph Attention Networks", arXiv:1710.10903)
#
#   Input (13 features)
#      -> GATLayer1(F=13, F'=4, K=4 heads, CONCAT, ELU)   -> H1 (N, 16)
#      -> GATLayer2(F=16, F'=16, K=2 heads, AVERAGE, tanh) -> H2 (N, 16)
#      -> LinearOutputLayer(16 -> 1, training head only)
#
# Why GAT instead of GCN (featurizer_submission_6)?
#   GCN's renormalization trick uses A_hat = D~^{-1/2}(A+I)D~^{-1/2}, giving
#   every neighbour a FIXED structural weight that depends only on degree.
#   GAT replaces those static weights with LEARNED, per-pair attention
#   coefficients alpha_ij = softmax_j( LeakyReLU( a^T [W h_i || W h_j] ) ).
#   In CDR data, two neighbours of the same degree can carry very different
#   wealth signal (your family member vs a spam caller who also reached you
#   once). GAT lets the model up-weight the informative neighbour during
#   aggregation, which GCN cannot do. Attention also breaks the GCN
#   oversmoothing failure mode: at 2 hops, node representations can remain
#   distinct because each edge has its own scalar weight per head.
#
# Multi-head attention (Eq. 5 of the paper):
#   h'_i = ||_{k=1}^{K} sigma( sum_{j in N(i)} alpha^k_ij W^k h_j )
#   (concatenation in hidden layers, averaging in the final layer, Eq. 6).
#   We use K=4 heads in layer 1 (concat -> 16D = 4 heads * 4 features each)
#   and K=2 heads in layer 2 (averaged -> 16D). Multiple heads stabilize
#   training and let different heads specialise (e.g. one head may focus on
#   high-volume contacts, another on bidirectional links).
#
# Masked attention:
#   Attention is computed ONLY for pairs (i,j) that exist as edges in the
#   CDR graph (plus self-loops). This preserves locality -- every node
#   attends only to its actual call/SMS neighbours -- and makes the compute
#   sparse-linear in |E| rather than quadratic in N.
#
# Node features (13), unchanged from submission_6 so the GCN/GAT comparison
# is controlled: log_n_antennas, entropy_of_antennas, log_radius_of_gyration,
# log_n_contacts_call, entropy_of_contacts_call, reciprocity, call_text_ratio,
# active_day_fraction, log_total_duration, has_intl_calls, has_mobile_money,
# mm_log_total, log_in_degree.
#
# Output: gat_h1_0..15, gat_h2_0..15, gat_pred, gat_in_graph  (34 features)
#   gat_h1_*     -- 16D 1-hop attention embedding (K=4 heads concatenated)
#   gat_h2_*     -- 16D 2-hop attention embedding (K=2 heads averaged)
#   gat_pred     -- scalar predicted log-consumption
#   gat_in_graph -- 1.0 for all CDR phones; fillna(0) marks non-CDR phones
#   Multi-scale output follows JK-Net (Xu et al., ICML 2018).
#
# Hyperparameters (aligned with the paper's transductive setup):
#   lr=0.005, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0005 (L2=5e-4)
#   LeakyReLU slope alpha=0.2, attention dropout p=0.3
#   max_epochs=3000, PATIENCE=100  (lower than GCN because attention adds
#   more parameters per hop and converges faster per epoch)
#
# Parameter count:
#   Layer 1: 4 heads * (W:4x13 + a_src:4 + a_dst:4) = 4*(52+4+4)    =  240
#   Layer 2: 2 heads * (W:16x16 + a_src:16 + a_dst:16) = 2*(256+32) =  576
#   Linear:  1*16 + 1                                                 =   17
#   Total                                                              =  833
#
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import entropy as gat_entropy
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class Featurizer:

    def name(self):
        return 'gat'

    def featurize(
        self,
        cdr=None,
        mobile_money=None,
        mobile_data=None,
        recharges=None,
        antennas=None,
        shapefiles=None,
        consumption=None
    ):
        if cdr is None or len(cdr) == 0:
            return pd.DataFrame()

        # -- Schema detection --------------------------------------------------
        caller_col    = self._col(cdr, ['caller_msisdn', 'caller_id', 'phone_number'])
        recipient_col = self._col(cdr, ['recipient_msisdn', 'recipient_id', 'callee_msisdn'])
        dt_col        = self._col(cdr, ['datetime', 'timestamp', 'date'])
        dur_col       = self._col(cdr, ['duration'])
        intl_col      = self._col(cdr, ['international'])
        ant_col       = self._col(cdr, ['caller_antenna_id', 'antenna_id', 'site_id'])
        type_col      = self._col(cdr, ['txn_type', 'call_type', 'type'])

        if caller_col is None or recipient_col is None:
            return pd.DataFrame()

        # -- Pre-process CDR ---------------------------------------------------
        cdr = cdr.copy()
        if dt_col:
            cdr['_dt'] = pd.to_datetime(cdr[dt_col], errors='coerce')
        if dur_col:
            cdr[dur_col] = pd.to_numeric(cdr[dur_col], errors='coerce').fillna(0.0)
        if intl_col:
            cdr[intl_col] = pd.to_numeric(cdr[intl_col], errors='coerce').fillna(0.0)

        if type_col and cdr[type_col].dtype == object:
            call_mask = cdr[type_col].str.lower().str.contains('call', na=False)
            cdr_calls = cdr[call_mask] if call_mask.sum() > 0 else cdr
        else:
            cdr_calls = cdr

        # -- Build node index from ALL phones (callers + recipients) -----------
        phones = pd.Index(
            pd.concat([cdr[caller_col], cdr[recipient_col]]).dropna().unique()
        )
        p2i = {p: i for i, p in enumerate(phones)}
        N   = len(phones)

        # -- Weighted undirected adjacency (scipy sparse) ----------------------
        # GAT does NOT need the D~^{-1/2}(A+I)D~^{-1/2} renormalization -- the
        # attention mechanism learns its own per-edge weight. We still build a
        # sparse matrix to factor out duplicate edges, then extract the COO
        # edge list (src, dst) that feeds the masked-attention forward pass.
        ep = (cdr[[caller_col, recipient_col]]
              .dropna()
              .groupby([caller_col, recipient_col])
              .size()
              .reset_index(name='count'))
        si = np.array([p2i[p] for p in ep[caller_col]    if p in p2i])
        di = np.array([p2i[p] for p in ep[recipient_col] if p in p2i])
        wt = np.log1p(ep['count'].values.astype(float))
        sa = np.concatenate([si, di])
        da = np.concatenate([di, si])
        wa = np.concatenate([wt, wt])
        A  = sp.coo_matrix((wa, (sa, da)), shape=(N, N)).tocsr()

        # Add self-loops (every node attends to itself, per Eq. 3).
        A_hat_coo = (A + sp.eye(N)).tocoo()
        edges_src = A_hat_coo.row.astype(np.int64)   # (E,) -- attending node i
        edges_dst = A_hat_coo.col.astype(np.int64)   # (E,) -- attended  node j

        # -- 13 node features for ALL N phones ---------------------------------
        FEAT_COLS = [
            'log_n_antennas', 'entropy_of_antennas',
            'log_radius_of_gyration',
            'log_n_contacts_call', 'entropy_of_contacts_call',
            'reciprocity', 'call_text_ratio',
            'active_day_fraction', 'log_total_duration',
            'has_intl_calls', 'has_mobile_money', 'mm_log_total',
            'log_in_degree'
        ]
        N_FEAT = len(FEAT_COLS)   # 13
        feat = pd.DataFrame(0.0, index=phones, columns=FEAT_COLS)

        caller_grp = cdr.groupby(caller_col)
        call_grp   = cdr_calls.groupby(caller_col)

        def _ent(series):
            cnt = series.value_counts(normalize=True)
            return float(gat_entropy(cnt)) if len(cnt) > 0 else 0.0

        # 1. log_n_antennas
        if ant_col:
            na = caller_grp[ant_col].nunique()
            na_in = na[na.index.isin(feat.index)]
            feat.loc[na_in.index, 'log_n_antennas'] = np.log1p(na_in.values)

            # 2. entropy_of_antennas
            ae = caller_grp[ant_col].apply(_ent)
            ae_in = ae[ae.index.isin(feat.index)]
            feat.loc[ae_in.index, 'entropy_of_antennas'] = ae_in.values

        # 3. log_radius_of_gyration
        if ant_col and antennas is not None and len(antennas) > 0:
            ant_id_col = self._col(antennas, ['antenna_id'])
            lat_col_a  = self._col(antennas, ['latitude', 'lat'])
            lon_col_a  = self._col(antennas, ['longitude', 'lon', 'lng'])
            if ant_id_col and lat_col_a and lon_col_a:
                ant_loc = antennas.set_index(ant_id_col)[[lat_col_a, lon_col_a]].dropna()
                cdr_loc = cdr[[caller_col, ant_col]].dropna().merge(
                    ant_loc, left_on=ant_col, right_index=True, how='inner'
                )
                if len(cdr_loc) > 0:
                    mean_coords = cdr_loc.groupby(caller_col)[[lat_col_a, lon_col_a]].transform('mean')
                    cdr_loc['_dlat2'] = ((cdr_loc[lat_col_a] - mean_coords[lat_col_a]) * 111.0) ** 2
                    cdr_loc['_dlon2'] = ((cdr_loc[lon_col_a] - mean_coords[lon_col_a]) * 110.0) ** 2
                    rog = np.sqrt(
                        cdr_loc.groupby(caller_col)[['_dlat2', '_dlon2']].mean().sum(axis=1)
                    )
                    rog_in = rog[rog.index.isin(feat.index)]
                    feat.loc[rog_in.index, 'log_radius_of_gyration'] = np.log1p(rog_in.values)

        # 4. log_n_contacts_call
        nc = call_grp[recipient_col].nunique()
        nc_in = nc[nc.index.isin(feat.index)]
        feat.loc[nc_in.index, 'log_n_contacts_call'] = np.log1p(nc_in.values)

        # 5. entropy_of_contacts_call
        ce = call_grp[recipient_col].apply(_ent)
        ce_in = ce[ce.index.isin(feat.index)]
        feat.loc[ce_in.index, 'entropy_of_contacts_call'] = ce_in.values

        # 6. reciprocity
        fwd_edges = cdr_calls[[caller_col, recipient_col]].dropna().drop_duplicates()
        mutual = fwd_edges.merge(
            fwd_edges,
            left_on=[caller_col, recipient_col],
            right_on=[recipient_col, caller_col],
            suffixes=('', '_rev')
        )
        n_mutual = mutual.groupby(caller_col).size()
        n_out    = fwd_edges.groupby(caller_col)[recipient_col].nunique()
        recip    = (n_mutual / n_out).fillna(0.0)
        recip_in = recip[recip.index.isin(feat.index)]
        feat.loc[recip_in.index, 'reciprocity'] = recip_in.values

        # 7. call_text_ratio
        n_calls_per_user = call_grp.size() if len(cdr_calls) > 0 else pd.Series(dtype=float)
        n_total_per_user = caller_grp.size()
        ctr = (n_calls_per_user / n_total_per_user.clip(lower=1)).fillna(0.0)
        ctr_in = ctr[ctr.index.isin(feat.index)]
        feat.loc[ctr_in.index, 'call_text_ratio'] = ctr_in.values

        # 8. active_day_fraction
        if dt_col:
            obs_days = max((cdr['_dt'].max() - cdr['_dt'].min()).days + 1, 1)
            active = caller_grp['_dt'].apply(lambda x: x.dt.date.nunique())
            act_in = active[active.index.isin(feat.index)]
            feat.loc[act_in.index, 'active_day_fraction'] = (act_in / obs_days).values

        # 9. log_total_duration
        if dur_col:
            tot_dur = call_grp[dur_col].sum()
            td_in = tot_dur[tot_dur.index.isin(feat.index)]
            feat.loc[td_in.index, 'log_total_duration'] = np.log1p(td_in.values)

        # 10. has_intl_calls
        if intl_col:
            intl = (caller_grp[intl_col].max() > 0).astype(float)
            intl_in = intl[intl.index.isin(feat.index)]
            feat.loc[intl_in.index, 'has_intl_calls'] = intl_in.values

        # 11 & 12. Mobile money
        if mobile_money is not None and len(mobile_money) > 0:
            mm_caller = self._col(mobile_money, ['caller_id', 'sender_msisdn', 'phone_number'])
            mm_amt    = self._col(mobile_money, ['amount'])
            if mm_caller and mm_amt:
                mm = mobile_money.copy()
                mm['_amt']     = pd.to_numeric(mm[mm_amt], errors='coerce').fillna(0.0)
                mm['_log_amt'] = np.log1p(mm['_amt'])
                mm_grp   = mm.groupby(mm_caller)
                mm_has   = mm_grp.size().index
                feat.loc[feat.index.isin(mm_has), 'has_mobile_money'] = 1.0
                mm_tot   = mm_grp['_log_amt'].sum()
                mm_tot_g = mm_tot[mm_tot.index.isin(feat.index)]
                feat.loc[mm_tot_g.index, 'mm_log_total'] = mm_tot_g.values

        # 13. log_in_degree
        in_deg = cdr.groupby(recipient_col)[caller_col].nunique()
        in_deg_in = in_deg[in_deg.index.isin(feat.index)]
        feat.loc[in_deg_in.index, 'log_in_degree'] = np.log1p(in_deg_in.values)

        # Standardize
        X_gat = StandardScaler().fit_transform(feat.values.astype(float))
        X_gat = np.nan_to_num(X_gat, nan=0.0)

        # -- GAT building blocks -----------------------------------------------

        def glorot_init(nin, nout):
            # Glorot/Xavier uniform (the initialization recommended in the paper).
            sd = np.sqrt(6.0 / (nin + nout))
            return np.random.uniform(-sd, sd, size=(nout, nin))

        class AdamOptim:
            """Shared Adam+decoupled-WD optimizer. Tracks optim.out for gradient
            chaining between layers (same pattern as the GCN submission)."""
            def __init__(self, lr=0.005, wd=0.0005, beta1=0.9, beta2=0.999, eps=1e-8):
                self.lr = lr; self.wd = wd
                self.beta1 = beta1; self.beta2 = beta2; self.eps = eps
                self.t = 0
                self._out = None; self.bs = None
            @property
            def out(self): return self._out
            @out.setter
            def out(self, y): self._out = y
            def step(self):
                self.t += 1

        class GATLayer:
            """
            Graph Attention Layer -- numpy implementation of Eqs. 1--6 from
            Velickovic et al. 2018.

                e_ij   = LeakyReLU( a^T [ W h_i || W h_j ] )           (Eq. 3)
                alpha_ij = softmax_j(e_ij) over j in N(i) u {i}        (Eq. 2)
                h'_i   = sigma( sum_j alpha_ij W h_j )                 (Eq. 4)
                h'_i   = ||_k or mean_k of (K heads of above)          (Eqs. 5-6)

            Masked attention: e_ij is only evaluated for (i,j) in the edge
            list, so compute is O(|E|) per head rather than O(N^2).

            The decomposition a^T [Wh_i || Wh_j] = a_src^T Wh_i + a_dst^T Wh_j
            lets us compute two per-node scalars and sum them along the edge
            list, avoiding ever materialising (N, N) attention matrices.
            """

            def __init__(self, n_in, n_out, n_heads, concat,
                         activation, leaky_alpha=0.2, attn_dropout=0.3):
                self.n_in        = n_in
                self.n_out       = n_out            # features PER HEAD
                self.K           = n_heads
                self.concat      = concat           # True -> intermediate, False -> final (avg)
                self.activation  = activation       # 'elu' | 'tanh' | 'linear'
                self.leaky_alpha = leaky_alpha
                self.attn_dropout = attn_dropout

                # Per-head weights.  W has shape (K, n_out, n_in).
                # a_src, a_dst have shape (K, n_out) -- the two halves of the
                # 2F'-dim attention vector in Eq. 3.
                self.W     = np.stack([glorot_init(n_in,  n_out) for _ in range(n_heads)])
                self.a_src = np.stack([glorot_init(n_out, 1).flatten() for _ in range(n_heads)])
                self.a_dst = np.stack([glorot_init(n_out, 1).flatten() for _ in range(n_heads)])

                self.mW     = np.zeros_like(self.W)
                self.vW     = np.zeros_like(self.W)
                self.ma_src = np.zeros_like(self.a_src)
                self.va_src = np.zeros_like(self.a_src)
                self.ma_dst = np.zeros_like(self.a_dst)
                self.va_dst = np.zeros_like(self.a_dst)

            def _act_fwd(self, z):
                if self.activation == 'elu':
                    return np.where(z > 0, z, np.exp(np.minimum(z, 0.0)) - 1.0)
                if self.activation == 'tanh':
                    return np.tanh(z)
                return z

            def _act_grad(self, z, a):
                # a = activation(z); return d activation(z) / d z at z.
                if self.activation == 'elu':
                    # ELU'(z) = 1 if z > 0 else exp(z) = a + 1 where z<=0
                    return np.where(z > 0, 1.0, a + 1.0)
                if self.activation == 'tanh':
                    return 1.0 - a * a
                return np.ones_like(z)

            def forward(self, edges_src, edges_dst, H, N, training=True):
                """Masked multi-head self-attention. Returns (N, K*n_out)
                if concat else (N, n_out)."""
                self._H         = H
                self._src       = edges_src
                self._dst       = edges_dst
                self._N         = N
                self._training  = training
                self._Wh_all    = np.zeros((self.K, N, self.n_out))
                self._cache     = []
                head_outputs    = []

                for k in range(self.K):
                    W   = self.W[k]       # (n_out, n_in)
                    a_s = self.a_src[k]    # (n_out,)
                    a_d = self.a_dst[k]    # (n_out,)

                    # 1) Shared linear transform: Wh_i for every node i.
                    Wh = H @ W.T                            # (N, n_out)
                    self._Wh_all[k] = Wh

                    # 2) Per-node attention scalars -- the two halves of
                    #    a^T [Wh_i || Wh_j] decomposed by linearity.
                    alpha_src = Wh @ a_s                    # (N,) -- a_src^T Wh_i
                    alpha_dst = Wh @ a_d                    # (N,) -- a_dst^T Wh_j

                    # 3) e_ij for each edge (i,j), then LeakyReLU (Eq. 3).
                    e_pre     = alpha_src[edges_src] + alpha_dst[edges_dst]   # (E,)
                    leak_mask = (e_pre > 0).astype(np.float64)
                    e         = np.where(e_pre > 0, e_pre, self.leaky_alpha * e_pre)

                    # 4) Softmax over j in N(i) u {i} (Eq. 2), with per-source
                    #    max subtraction for numerical stability.
                    e_max = np.full(N, -np.inf)
                    np.maximum.at(e_max, edges_src, e)
                    e_max = np.where(np.isfinite(e_max), e_max, 0.0)
                    e_exp = np.exp(e - e_max[edges_src])             # (E,)
                    denom = np.zeros(N)
                    np.add.at(denom, edges_src, e_exp)
                    denom = np.maximum(denom, 1e-12)
                    alpha = e_exp / denom[edges_src]                  # (E,)

                    # 5) Attention dropout (inverted dropout, as in the paper).
                    if training and self.attn_dropout > 0:
                        mask = (np.random.rand(len(alpha)) > self.attn_dropout).astype(np.float64)
                        alpha_drop = alpha * mask / (1.0 - self.attn_dropout)
                    else:
                        mask = None
                        alpha_drop = alpha

                    # 6) Aggregate: h_i = sum_j alpha_ij Wh_j (pre-activation).
                    msgs  = Wh[edges_dst] * alpha_drop[:, None]       # (E, n_out)
                    h_pre = np.zeros((N, self.n_out))
                    np.add.at(h_pre, edges_src, msgs)

                    self._cache.append({
                        'alpha': alpha, 'alpha_drop': alpha_drop, 'mask': mask,
                        'leak_mask': leak_mask, 'h_pre': h_pre
                    })
                    head_outputs.append(h_pre)

                # 7) Multi-head combination, Eqs. 5-6.
                if self.concat:
                    Z = np.concatenate(head_outputs, axis=1)          # (N, K*n_out)
                else:
                    Z = np.mean(np.stack(head_outputs, axis=0), axis=0)  # (N, n_out)

                self._Z   = Z
                self._act = self._act_fwd(Z)
                return self._act

            def backward(self, optim, update=True):
                """Backprop. Reads incoming grad from optim.out (shape of
                this layer's output) and writes outgoing grad dH back to
                optim.out, exactly like the GCN submission's chaining."""
                dAct = optim.out                                      # (N, *) activation grad
                dZ   = dAct * self._act_grad(self._Z, self._act)      # same shape

                # Split Z-grad across the K heads, inverting concat / mean.
                if self.concat:
                    dhead = [dZ[:, k*self.n_out:(k+1)*self.n_out] for k in range(self.K)]
                else:
                    dhead = [dZ / self.K for _ in range(self.K)]

                dH = np.zeros_like(self._H)                           # grad to pass below

                bs = optim.bs if optim.bs else 1

                for k in range(self.K):
                    dh_out    = dhead[k]                              # (N, n_out)
                    cache     = self._cache[k]
                    Wh        = self._Wh_all[k]
                    W         = self.W[k]
                    a_s       = self.a_src[k]
                    a_d       = self.a_dst[k]
                    alpha     = cache['alpha']
                    alpha_drop = cache['alpha_drop']
                    mask      = cache['mask']
                    leak_mask = cache['leak_mask']

                    src = self._src
                    dst = self._dst

                    # -- (A) Message aggregation path ---------------------------
                    # h_pre[i] = sum_{e:src[e]=i} alpha_drop[e] * Wh[dst[e]]
                    #   d alpha_drop[e] = dh_out[src[e]] . Wh[dst[e]]
                    #   d Wh[dst[e]]   += alpha_drop[e] * dh_out[src[e]]
                    d_alpha_drop = np.einsum('ef,ef->e', dh_out[src], Wh[dst])
                    dWh = np.zeros_like(Wh)
                    np.add.at(dWh, dst, alpha_drop[:, None] * dh_out[src])

                    # -- (B) Attention dropout backward -------------------------
                    if mask is not None:
                        d_alpha = d_alpha_drop * mask / (1.0 - self.attn_dropout)
                    else:
                        d_alpha = d_alpha_drop

                    # -- (C) Softmax backward (Jacobian per source group) -------
                    # alpha[e] = exp_e[e] / denom[src[e]]
                    # d e[e] = alpha[e] * (d_alpha[e] - sum_{e':src[e']=src[e]} alpha[e']*d_alpha[e'])
                    s_weighted = np.zeros(self._N)
                    np.add.at(s_weighted, src, alpha * d_alpha)
                    d_e = alpha * (d_alpha - s_weighted[src])

                    # -- (D) LeakyReLU backward --------------------------------
                    d_e_pre = np.where(leak_mask > 0, d_e, self.leaky_alpha * d_e)

                    # -- (E) Attention scalar backward --------------------------
                    # e_pre[e] = alpha_src[src[e]] + alpha_dst[dst[e]]
                    d_alpha_src = np.zeros(self._N)
                    d_alpha_dst = np.zeros(self._N)
                    np.add.at(d_alpha_src, src, d_e_pre)
                    np.add.at(d_alpha_dst, dst, d_e_pre)

                    # alpha_src = Wh @ a_s  ->  dWh += outer(d_alpha_src, a_s)
                    #                           da_s = Wh^T @ d_alpha_src
                    dWh += np.outer(d_alpha_src, a_s)
                    dWh += np.outer(d_alpha_dst, a_d)
                    da_s = Wh.T @ d_alpha_src
                    da_d = Wh.T @ d_alpha_dst

                    # -- (F) Shared linear backward -----------------------------
                    # Wh = H @ W^T  ->  dW = dWh^T @ H ;  dH += dWh @ W
                    dW  = dWh.T @ self._H
                    dH += dWh @ W

                    # Per-sample averaging, matching the GCN submission.
                    dW   /= bs
                    da_s /= bs
                    da_d /= bs

                    if update:
                        self._adam(dW, da_s, da_d, k, optim)

                optim.out = dH      # chain gradient to the layer below

            def _adam(self, dW, da_s, da_d, k, optim):
                t = max(optim.t, 1)

                self.mW[k] = optim.beta1 * self.mW[k] + (1 - optim.beta1) * dW
                self.vW[k] = optim.beta2 * self.vW[k] + (1 - optim.beta2) * dW ** 2
                mh = self.mW[k] / (1 - optim.beta1 ** t)
                vh = self.vW[k] / (1 - optim.beta2 ** t)
                self.W[k]     -= optim.lr * mh / (np.sqrt(vh) + optim.eps)
                self.W[k]     -= optim.lr * optim.wd * self.W[k]

                self.ma_src[k] = optim.beta1 * self.ma_src[k] + (1 - optim.beta1) * da_s
                self.va_src[k] = optim.beta2 * self.va_src[k] + (1 - optim.beta2) * da_s ** 2
                mh = self.ma_src[k] / (1 - optim.beta1 ** t)
                vh = self.va_src[k] / (1 - optim.beta2 ** t)
                self.a_src[k] -= optim.lr * mh / (np.sqrt(vh) + optim.eps)
                self.a_src[k] -= optim.lr * optim.wd * self.a_src[k]

                self.ma_dst[k] = optim.beta1 * self.ma_dst[k] + (1 - optim.beta1) * da_d
                self.va_dst[k] = optim.beta2 * self.va_dst[k] + (1 - optim.beta2) * da_d ** 2
                mh = self.ma_dst[k] / (1 - optim.beta1 ** t)
                vh = self.va_dst[k] / (1 - optim.beta2 ** t)
                self.a_dst[k] -= optim.lr * mh / (np.sqrt(vh) + optim.eps)
                self.a_dst[k] -= optim.lr * optim.wd * self.a_dst[k]

        class LinearOutputLayer:
            """Regression head -- identical to the GCN submission so the only
            architectural difference between 6.py and 6.2.py is GCN vs GAT."""
            def __init__(self, n_in):
                self.W  = glorot_init(n_in, 1)
                self.b  = np.zeros(1)
                self.mW = np.zeros_like(self.W)
                self.vW = np.zeros_like(self.W)
                self.mb = 0.0; self.vb = 0.0
            def forward(self, H):
                self._H = H
                return (self.W @ H.T).flatten() + self.b[0]
            def mse(self, Yhat, Y_true, idx):
                return float(np.mean((Yhat[idx] - Y_true) ** 2))
            def backward(self, optim, Yhat, Y_true, train_nodes, update=True):
                N_all, n_train  = len(self._H), len(train_nodes)
                dL              = np.zeros(N_all)
                dL[train_nodes] = 2.0 * (Yhat[train_nodes] - Y_true) / n_train
                optim.out       = np.outer(dL, self.W[0])
                optim.bs        = n_train
                dW              = (dL[train_nodes].reshape(1, -1) @ self._H[train_nodes]) / n_train
                db              = float(dL[train_nodes].mean())
                if update:
                    t = max(optim.t, 1)
                    self.mW = optim.beta1 * self.mW + (1 - optim.beta1) * dW
                    self.vW = optim.beta2 * self.vW + (1 - optim.beta2) * dW ** 2
                    mW_hat = self.mW / (1 - optim.beta1 ** t)
                    vW_hat = self.vW / (1 - optim.beta2 ** t)
                    self.W -= optim.lr * mW_hat / (np.sqrt(vW_hat) + optim.eps)
                    self.W -= optim.lr * optim.wd * self.W
                    self.mb = optim.beta1 * self.mb + (1 - optim.beta1) * db
                    self.vb = optim.beta2 * self.vb + (1 - optim.beta2) * db ** 2
                    mb_hat = self.mb / (1 - optim.beta1 ** t)
                    vb_hat = self.vb / (1 - optim.beta2 ** t)
                    self.b -= optim.lr * mb_hat / (np.sqrt(vb_hat) + optim.eps)

        # -- Label resolution --------------------------------------------------
        N_HIDDEN = 16          # dimension of BOTH embedding outputs H1 and H2
        K1, F1   = 4, 4        # layer 1: 4 heads * 4 features, concat -> 16D
        K2, F2   = 2, 16       # layer 2: 2 heads * 16 features, averaged -> 16D
        labeled_idx = None
        Y_labeled   = None

        if consumption is not None and len(consumption) > 0:
            if isinstance(consumption, pd.Series):
                log_cons = pd.to_numeric(consumption, errors='coerce').dropna()
            elif 'log_consumption' in consumption.columns:
                log_cons = pd.to_numeric(
                    consumption['log_consumption'], errors='coerce'
                ).dropna()
            elif 'consumption' in consumption.columns:
                log_cons = np.log1p(
                    pd.to_numeric(consumption['consumption'], errors='coerce')
                ).dropna()
            else:
                log_cons = None

            if log_cons is not None:
                labeled_phones = [p for p in log_cons.index if p in p2i]
                if len(labeled_phones) >= 20:
                    labeled_idx = np.array([p2i[p] for p in labeled_phones])
                    Y_labeled   = log_cons.loc[labeled_phones].values

        if labeled_idx is None:
            return pd.DataFrame()

        # -- 2-layer GAT training ----------------------------------------------
        # Forward:  X -> GAT1(13->16, K=4 concat ELU) -> GAT2(16->16, K=2 avg tanh) -> Linear(16->1)
        # Backward: Linear -> GAT2 -> GAT1  (grad flows via optim.out)
        np.random.seed(42)
        gat1 = GATLayer(N_FEAT,   F1, n_heads=K1, concat=True,  activation='elu')
        gat2 = GATLayer(K1 * F1,  F2, n_heads=K2, concat=False, activation='tanh')
        outl = LinearOutputLayer(N_HIDDEN)

        if len(labeled_idx) >= 20:
            opt = AdamOptim(lr=0.005, wd=0.0005)

            tr_rel, te_rel = train_test_split(
                np.arange(len(labeled_idx)), test_size=0.2, random_state=42
            )
            train_nodes = labeled_idx[tr_rel]
            test_nodes  = labeled_idx[te_rel]
            Y_train     = Y_labeled[tr_rel]
            Y_test      = Y_labeled[te_rel]

            outl.b[0]  = float(Y_train.mean())
            best_loss  = np.inf
            best_W0    = (gat1.W.copy(), gat1.a_src.copy(), gat1.a_dst.copy())
            best_W1    = (gat2.W.copy(), gat2.a_src.copy(), gat2.a_dst.copy())
            best_W2    = outl.W.copy()
            best_b     = outl.b.copy()
            es_count   = 0

            for _ in range(3000):
                # Forward (with attention dropout active)
                H1   = gat1.forward(edges_src, edges_dst, X_gat, N, training=True)
                H2   = gat2.forward(edges_src, edges_dst, H1,    N, training=True)
                Yhat = outl.forward(H2)

                te_loss = outl.mse(Yhat, Y_test, test_nodes)

                # Backward
                outl.backward(opt, Yhat, Y_train, train_nodes, update=True)
                gat2.backward(opt, update=True)
                gat1.backward(opt, update=True)
                opt.step()

                if te_loss < best_loss:
                    best_loss = te_loss
                    best_W0   = (gat1.W.copy(), gat1.a_src.copy(), gat1.a_dst.copy())
                    best_W1   = (gat2.W.copy(), gat2.a_src.copy(), gat2.a_dst.copy())
                    best_W2   = outl.W.copy()
                    best_b    = outl.b.copy()
                    es_count  = 0
                else:
                    es_count += 1
                    if es_count >= 100:
                        break

            gat1.W, gat1.a_src, gat1.a_dst = best_W0
            gat2.W, gat2.a_src, gat2.a_dst = best_W1
            outl.W = best_W2
            outl.b = best_b

        # -- Final forward pass (deterministic: no attention dropout) ---------
        H1_final   = gat1.forward(edges_src, edges_dst, X_gat, N, training=False)
        H2_final   = gat2.forward(edges_src, edges_dst, H1_final, N, training=False)
        Yhat_final = outl.forward(H2_final)

        # -- Build output DataFrame (JK-Net: H1 + H2 + scalar + flag) ---------
        # H1 -- 1-hop attention embedding (K=4 heads concatenated, ELU)
        # H2 -- 2-hop attention embedding (K=2 heads averaged, tanh)
        # Both are novel vs CIDER; downstream RF selects the useful scale.
        emb_dict = {}
        for i in range(N_HIDDEN):
            emb_dict[f'gat_h1_{i}'] = H1_final[:, i]
        for i in range(N_HIDDEN):
            emb_dict[f'gat_h2_{i}'] = H2_final[:, i]
        emb_dict['gat_pred']     = Yhat_final
        emb_dict['gat_in_graph'] = 1.0
        gat_df = pd.DataFrame(emb_dict, index=phones)
        gat_df.index.name = 'phone_number'

        return gat_df.fillna(0.0)

    def _col(self, df, candidates):
        """Return the first matching column name from candidates, or None."""
        for c in candidates:
            if df is not None and c in df.columns:
                return c
        return None
