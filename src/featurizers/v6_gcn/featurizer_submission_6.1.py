
# ------ 2-Layer GCN Wealth Featurizer v4 (featurizer_submission_6.1.py) ------
#
# Architecture: 2-layer GCN (Kipf & Welling, ICLR 2017) with dropout
#   Input (15 features) -> GCNLayer1(15->16, tanh) -> Dropout(0.5)
#                       -> GCNLayer2(16->16, tanh) -> LinearOutputLayer(16->1)
#
# Changes from v3 (submission_6):
#   - Input features: 13 -> 15.
#     Added 2 novel graph-structural metrics CIDER fundamentally cannot compute:
#       pagerank          -- directed-graph recursive centrality (power iteration)
#       clustering_coeff  -- fraction of neighbor pairs that are connected
#     These enrich embeddings with graph-structural signal orthogonal to CIDER.
#     v3 had 11/13 inputs overlapping with CIDER -> embeddings collinear with CIDER.
#     v4 has 5/15 genuinely novel inputs (reciprocity, call_text_ratio, pagerank,
#     clustering_coeff, log_radius_of_gyration) -> more orthogonal embeddings.
#   - Dropout (p=0.5) between GCN layers during training (Kipf & Welling 2017).
#     Inverted dropout: scale by 1/(1-p) during training, no scaling at inference.
#     Forces distributed representations, decorrelates embedding dimensions,
#     reduces overfitting to labeled nodes. NOT applied during final embedding.
#
# Why these changes improve merged R²:
#   v3 Ridge merged = -151K and NN merged = -84 indicate catastrophic collinearity
#   between GCN embeddings and CIDER. Root cause: 11/13 v3 inputs overlap CIDER.
#   Adding PageRank + clustering_coeff (impossible for CIDER to derive) increases
#   the novel signal fraction. Dropout decorrelates embedding dimensions.
#   Expected: higher RF merged lift + less catastrophic Ridge/NN.
#
# Output: gcn_h1_0..15, gcn_h2_0..15, gcn_pred, gcn_in_graph  (34 features)
#   Multi-scale JK-Net (Xu et al., ICML 2018).
#
# Hyperparameters: same as v3 (AdamW, lr=0.001, wd=0.005, patience=300, max 10k)
# Parameter count: (16,15)=240 + (16,16)=256 + (1,16)+1=17 = 513 total
#
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import entropy as gcn_entropy
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class Featurizer:

    def name(self):
        return 'gcn_v4'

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

        # Filter to voice calls only (if type column exists)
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

        # -- Edge list ---------------------------------------------------------
        ep = (cdr[[caller_col, recipient_col]]
              .dropna()
              .groupby([caller_col, recipient_col])
              .size()
              .reset_index(name='count'))
        si = np.array([p2i[p] for p in ep[caller_col]    if p in p2i])
        di = np.array([p2i[p] for p in ep[recipient_col] if p in p2i])
        wt = np.log1p(ep['count'].values.astype(float))

        # Directed adjacency (for PageRank -- caller->recipient)
        A_dir = sp.coo_matrix((wt, (si, di)), shape=(N, N)).tocsr()

        # Symmetric adjacency (for GCN and clustering coefficient)
        sa = np.concatenate([si, di])
        da = np.concatenate([di, si])
        wa = np.concatenate([wt, wt])
        A  = sp.coo_matrix((wa, (sa, da)), shape=(N, N)).tocsr()

        # -- Renormalization trick: A_hat = D_tilde^{-1/2} (A+I) D_tilde^{-1/2}
        A_tilde   = A + sp.eye(N)
        d_tilde   = np.array(A_tilde.sum(axis=1)).flatten()
        d_tilde   = np.maximum(d_tilde, 1e-10)
        D_invroot = sp.diags(d_tilde ** -0.5)
        A_hat     = D_invroot @ A_tilde @ D_invroot

        # -- PageRank on directed CDR graph ------------------------------------
        # Power iteration with teleportation d=0.85, 50 iterations.
        # Captures recursive centrality: "how many important people call me?"
        # CIDER computes per-user stats only; PageRank requires full graph
        # traversal -- genuinely novel signal for downstream models.
        out_deg  = np.array(A_dir.sum(axis=1)).flatten()
        dangling = (out_deg == 0)
        out_safe = np.maximum(out_deg, 1e-10)
        M_pr     = sp.diags(1.0 / out_safe) @ A_dir   # row-stochastic
        pr       = np.ones(N) / N
        for _ in range(50):
            dm = pr[dangling].sum()
            pr = (1.0 - 0.85) / N + 0.85 * (M_pr.T @ pr + dm / N)

        # -- Local clustering coefficient (undirected binary graph) ------------
        # Fraction of neighbor pairs that are connected (community tightness).
        # Requires examining edges between neighbors -- CIDER cannot compute.
        # Guarded: A_bin @ A_bin can be expensive on very large graphs.
        cc = np.zeros(N)
        if N <= 200000:
            A_bin   = (A > 0).astype(float)
            deg_bin = np.array(A_bin.sum(axis=1)).flatten()
            A2      = A_bin @ A_bin
            tri     = np.array(A_bin.multiply(A2).sum(axis=1)).flatten() / 2.0
            possible = deg_bin * (deg_bin - 1)
            mask_cc  = possible > 0
            cc[mask_cc] = 2.0 * tri[mask_cc] / possible[mask_cc]

        # -- 15 node features for ALL N phones ---------------------------------
        FEAT_COLS = [
            'log_n_antennas', 'entropy_of_antennas',
            'log_radius_of_gyration',
            'log_n_contacts_call', 'entropy_of_contacts_call',
            'reciprocity', 'call_text_ratio',
            'active_day_fraction', 'log_total_duration',
            'has_intl_calls', 'has_mobile_money', 'mm_log_total',
            'log_in_degree',
            'pagerank', 'clustering_coeff'
        ]
        N_FEAT = len(FEAT_COLS)   # 15
        feat = pd.DataFrame(0.0, index=phones, columns=FEAT_COLS)

        caller_grp = cdr.groupby(caller_col)
        call_grp   = cdr_calls.groupby(caller_col)

        def _ent(series):
            cnt = series.value_counts(normalize=True)
            return float(gcn_entropy(cnt)) if len(cnt) > 0 else 0.0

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

        # 6. reciprocity -- fraction of call contacts who also call back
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

        # 7. call_text_ratio -- calls / (calls + texts)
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

        # 13. log_in_degree -- unique callers who called this phone
        in_deg = cdr.groupby(recipient_col)[caller_col].nunique()
        in_deg_in = in_deg[in_deg.index.isin(feat.index)]
        feat.loc[in_deg_in.index, 'log_in_degree'] = np.log1p(in_deg_in.values)

        # 14. pagerank (computed above via power iteration on directed graph)
        feat['pagerank'] = pr

        # 15. clustering_coeff (computed above on undirected binary graph)
        feat['clustering_coeff'] = cc

        # Standardize
        X_gcn = StandardScaler().fit_transform(feat.values.astype(float))
        X_gcn = np.nan_to_num(X_gcn, nan=0.0)

        # -- GCN building blocks -----------------------------------------------

        def glorot_init(nin, nout):
            sd = np.sqrt(6.0 / (nin + nout))
            return np.random.uniform(-sd, sd, size=(nout, nin))

        class AdamOptim:
            def __init__(self, lr=0.001, wd=0.005, beta1=0.9, beta2=0.999, eps=1e-8):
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

        class GCNLayer:
            def __init__(self, n_in, n_out):
                self.W  = glorot_init(n_in, n_out)   # (n_out, n_in)
                self.mW = np.zeros_like(self.W)       # Adam first moment
                self.vW = np.zeros_like(self.W)       # Adam second moment
            def forward(self, A_hat, X):
                self._A = A_hat
                self._X = np.asarray(A_hat @ X).T    # (n_in, N)
                H = np.tanh(self.W @ self._X)
                self._H = H                            # (n_out, N)
                return H.T                             # (N, n_out)
            def backward(self, optim, update=True):
                dtanh     = 1.0 - self._H.T ** 2       # (N, n_out)
                d2        = optim.out * dtanh            # (N, n_out)
                self.grad = np.asarray(self._A @ d2) @ self.W  # (N, n_in)
                optim.out = self.grad                    # pass gradient to layer below
                dW        = (d2.T @ self._X.T) / optim.bs  # (n_out, n_in)
                if update:
                    # AdamW update
                    self.mW = optim.beta1 * self.mW + (1 - optim.beta1) * dW
                    self.vW = optim.beta2 * self.vW + (1 - optim.beta2) * dW ** 2
                    t = max(optim.t, 1)
                    mW_hat = self.mW / (1 - optim.beta1 ** t)
                    vW_hat = self.vW / (1 - optim.beta2 ** t)
                    self.W -= optim.lr * mW_hat / (np.sqrt(vW_hat) + optim.eps)
                    self.W -= optim.lr * optim.wd * self.W   # decoupled weight decay

        class LinearOutputLayer:
            def __init__(self, n_in):
                self.W  = glorot_init(n_in, 1)   # (1, n_in)
                self.b  = np.zeros(1)
                self.mW = np.zeros_like(self.W)
                self.vW = np.zeros_like(self.W)
                self.mb = 0.0; self.vb = 0.0
            def forward(self, H):
                self._H = H
                return (self.W @ H.T).flatten() + self.b[0]   # (N,)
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
                    # Weight Adam update
                    self.mW = optim.beta1 * self.mW + (1 - optim.beta1) * dW
                    self.vW = optim.beta2 * self.vW + (1 - optim.beta2) * dW ** 2
                    mW_hat = self.mW / (1 - optim.beta1 ** t)
                    vW_hat = self.vW / (1 - optim.beta2 ** t)
                    self.W -= optim.lr * mW_hat / (np.sqrt(vW_hat) + optim.eps)
                    self.W -= optim.lr * optim.wd * self.W   # decoupled weight decay
                    # Bias Adam update
                    self.mb = optim.beta1 * self.mb + (1 - optim.beta1) * db
                    self.vb = optim.beta2 * self.vb + (1 - optim.beta2) * db ** 2
                    mb_hat = self.mb / (1 - optim.beta1 ** t)
                    vb_hat = self.vb / (1 - optim.beta2 ** t)
                    self.b -= optim.lr * mb_hat / (np.sqrt(vb_hat) + optim.eps)

        # -- Label resolution --------------------------------------------------
        N_HIDDEN = 16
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

        # -- 2-layer GCN training with dropout ---------------------------------
        # Forward:  X -> GCN1(15->16) -> Dropout(0.5) -> GCN2(16->16) -> Linear(16->1)
        # Backward: Linear -> GCN2 -> Dropout -> GCN1
        DROPOUT_P = 0.5

        np.random.seed(42)
        gcn1 = GCNLayer(N_FEAT, N_HIDDEN)    # 15 -> 16 (1-hop)
        gcn2 = GCNLayer(N_HIDDEN, N_HIDDEN)  # 16 -> 16 (2-hop)
        outl = LinearOutputLayer(N_HIDDEN)    # 16 -> 1  (training head)

        if len(labeled_idx) >= 20:
            opt = AdamOptim(lr=0.001, wd=0.005)

            # 80/20 val split + val-loss early stopping
            tr_rel, te_rel = train_test_split(
                np.arange(len(labeled_idx)), test_size=0.2, random_state=42
            )
            train_nodes = labeled_idx[tr_rel]
            test_nodes  = labeled_idx[te_rel]
            Y_train     = Y_labeled[tr_rel]
            Y_test      = Y_labeled[te_rel]

            outl.b[0]  = float(Y_train.mean())
            best_loss  = np.inf
            best_W0    = gcn1.W.copy()
            best_W1    = gcn2.W.copy()
            best_W2    = outl.W.copy()
            best_b     = outl.b.copy()
            es_count   = 0

            for _ in range(10000):
                # Forward: 2-layer GCN with dropout between layers
                H1        = gcn1.forward(A_hat, X_gcn)              # (N, 16)
                drop_mask = (np.random.rand(*H1.shape) > DROPOUT_P).astype(float)
                H1_drop   = H1 * drop_mask / (1.0 - DROPOUT_P)     # inverted dropout
                H2        = gcn2.forward(A_hat, H1_drop)            # (N, 16)
                Yhat      = outl.forward(H2)                         # (N,)

                te_loss = outl.mse(Yhat, Y_test, test_nodes)

                # Backward: chain through all layers + dropout
                outl.backward(opt, Yhat, Y_train, train_nodes, update=True)
                gcn2.backward(opt, update=True)
                opt.out = opt.out * drop_mask / (1.0 - DROPOUT_P)   # gradient through dropout
                gcn1.backward(opt, update=True)
                opt.step()   # increment t for Adam bias correction

                if te_loss < best_loss:
                    best_loss = te_loss
                    best_W0   = gcn1.W.copy()
                    best_W1   = gcn2.W.copy()
                    best_W2   = outl.W.copy()
                    best_b    = outl.b.copy()
                    es_count  = 0
                else:
                    es_count += 1
                    if es_count >= 300:
                        break

            # Restore best weights
            gcn1.W = best_W0
            gcn2.W = best_W1
            outl.W = best_W2
            outl.b = best_b

        # -- Final forward pass (NO dropout) -----------------------------------
        H1_final   = gcn1.forward(A_hat, X_gcn)    # (N, 16) -- 1-hop
        H2_final   = gcn2.forward(A_hat, H1_final)  # (N, 16) -- 2-hop
        Yhat_final = outl.forward(H2_final)          # (N,)    -- scalar prediction

        # -- Build output DataFrame (JK-Net: H1 + H2 + scalar + flag) ---------
        emb_dict = {}
        for i in range(N_HIDDEN):
            emb_dict[f'gcn_h1_{i}'] = H1_final[:, i]
        for i in range(N_HIDDEN):
            emb_dict[f'gcn_h2_{i}'] = H2_final[:, i]
        emb_dict['gcn_pred']     = Yhat_final
        emb_dict['gcn_in_graph'] = 1.0
        gcn_df = pd.DataFrame(emb_dict, index=phones)
        gcn_df.index.name = 'phone_number'

        return gcn_df.fillna(0.0)

    def _col(self, df, candidates):
        """Return the first matching column name from candidates, or None."""
        for c in candidates:
            if df is not None and c in df.columns:
                return c
        return None
