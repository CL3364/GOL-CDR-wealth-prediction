
# ------ 2-Layer GCN Wealth Featurizer (featurizer_submission_6.py) ----------
#
# Architecture: 2-layer GCN (Kipf & Welling, ICLR 2017)
#   Input (13 features) -> GCNLayer1(13->16, tanh) -> GCNLayer2(16->16, tanh)
#                       -> LinearOutputLayer(16->1, training head only)
#
# Key change from submission_5:
#   - 2 GCN layers instead of 1: captures 2-hop neighborhood structure.
#     With 3 months of CDR data, the graph is dense enough for 2-hop
#     aggregation to capture transitive homophily (wealth clustering
#     in friends-of-friends) -- information CIDER fundamentally cannot derive.
#   - Outputs H2 (2-hop embeddings, 16-D) + gcn_pred (scalar) + gcn_in_graph
#     The scalar gives linear models (Lasso/Ridge) a pre-digested signal;
#     the 16-D embeddings give tree models (RF/LightGBM) richer structure.
#   - Reduced weight decay (0.005) -- more data needs less regularization
#   - Higher patience (300) and max_epochs (10000) -- 2-layer model with
#     larger dataset needs more training for convergence
#
# Node features (13) optimized for real Togo server schema:
#   Removed: log_mobiledata_days (mobile_data is EMPTY for Togo -- dead feature)
#   Added:   call_text_ratio     (voice calls cost more -- behavioral wealth proxy)
#            reciprocity          (mutual call-back fraction -- novel graph metric)
#            log_radius_of_gyration (geographic spread via antenna lat/lon)
#
# Why 2-hop matters for 3-month data:
#   1-month CDR: sparse graph, 2-hop neighborhoods are tiny -> 1-hop sufficient
#   3-month CDR: dense graph, 2-hop neighborhoods are well-populated ->
#     captures "community wealth" (my contacts' contacts' behavior) that
#     CIDER per-user features cannot encode.
#
# Output: gcn_h1_0..15, gcn_h2_0..15, gcn_pred, gcn_in_graph  (34 features)
#   gcn_h1_*     -- 16-D 1-hop graph embedding (direct contacts' features)
#   gcn_h2_*     -- 16-D 2-hop graph embedding (community-level features)
#   gcn_pred     -- scalar predicted log-consumption (useful for linear models)
#   gcn_in_graph -- 1.0 for all CDR phones; fillna(0) marks non-CDR phones
#
#   Multi-scale output follows JK-Net (Xu et al., ICML 2018):
#   concatenating intermediate representations lets the downstream model
#   select the most useful neighborhood scale at each split.
#
# Hyperparameters:
#   lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.005
#   N_HIDDEN=16, max_epochs=10000, PATIENCE=300
#
# Parameter count: (16,13)=208 + (16,16)=256 + (1,16)+1=17 = 481 total
#   Manageable for ~600-1000 labeled phones with early stopping.
#   Output is 34 features (16 H1 + 16 H2 + scalar + flag) but training
#   parameters remain 481 -- JK-Net output adds zero training cost.
# 
# Performance:
#   RF Stand-Alone
#       Holdout R²:       0.2612  (95% CI: 0.2321 – 0.2924)
#       Pearson:  0.5196  (95% CI: 0.4861 – 0.5621)
#       Holdout Spearman: 0.5069  (95% CI: 0.4699 – 0.5510)
#   RF Merged with Existing Features
#       Holdout R²:       0.3083  (95% CI: 0.2892 – 0.3336)
#       Pearson:  0.5647  (95% CI: 0.5345 – 0.5976)
#       Holdout Spearman: 0.5537  (95% CI: 0.5147 – 0.5934)
#
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import entropy as gcn_entropy
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class Featurizer:

    def name(self):
        return 'gcn_dump'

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

        # -- Weighted undirected adjacency (scipy sparse) ----------------------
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

        # -- Renormalization trick: A_hat = D_tilde^{-1/2} (A+I) D_tilde^{-1/2}
        A_tilde   = A + sp.eye(N)
        d_tilde   = np.array(A_tilde.sum(axis=1)).flatten()
        d_tilde   = np.maximum(d_tilde, 1e-10)
        D_invroot = sp.diags(d_tilde ** -0.5)
        A_hat     = D_invroot @ A_tilde @ D_invroot

        # -- 13 node features for ALL N phones ---------------------------------
        # Optimized for real Togo server schema:
        #   - Removed log_mobiledata_days (mobile_data is EMPTY for Togo)
        #   - Added call_text_ratio, reciprocity, log_radius_of_gyration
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

        # 3. log_radius_of_gyration -- geographic spread of antenna usage
        # Uses antennas table (lat/lon) joined with CDR caller_antenna_id.
        # One of the strongest wealth predictors in CDR poverty literature.
        # GCN propagation creates "my neighbors travel widely" -- novel signal.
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
                    # Vectorized radius of gyration per caller
                    mean_coords = cdr_loc.groupby(caller_col)[[lat_col_a, lon_col_a]].transform('mean')
                    # Approximate km at Togo latitude (~8N): 1 deg lat ~ 111km, 1 deg lon ~ 110km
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
        # Reciprocal relationships indicate social peers (friends) vs asymmetric
        # ones (customer-merchant). GCN propagation: "my neighbors have mutual
        # relationships" = stable community = wealth homophily. Novel graph metric.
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
        # Voice calls cost more money than texts. GCN propagation: "my community
        # prefers calling to texting" = community-level wealth signal.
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

        # Standardize
        _scaler = StandardScaler().fit(feat.values.astype(float))
        X_gcn = _scaler.transform(feat.values.astype(float))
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

        # -- 2-layer GCN training ----------------------------------------------
        # Forward:  X -> GCN1(13->16) -> GCN2(16->16) -> Linear(16->1)
        # Backward: Linear -> GCN2 -> GCN1  (gradient flows through optim.out)
        np.random.seed(42)
        gcn1 = GCNLayer(N_FEAT, N_HIDDEN)    # 13 -> 16 (1-hop)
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
                # Forward: 2-layer GCN
                H1   = gcn1.forward(A_hat, X_gcn)   # (N, 16) -- 1-hop
                H2   = gcn2.forward(A_hat, H1)       # (N, 16) -- 2-hop
                Yhat = outl.forward(H2)               # (N,)

                te_loss = outl.mse(Yhat, Y_test, test_nodes)

                # Backward: chain through all 3 layers
                outl.backward(opt, Yhat, Y_train, train_nodes, update=True)
                gcn2.backward(opt, update=True)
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

        # -- Final forward pass ------------------------------------------------
        H1_final   = gcn1.forward(A_hat, X_gcn)    # (N, 16) -- 1-hop
        H2_final   = gcn2.forward(A_hat, H1_final)  # (N, 16) -- 2-hop
        Yhat_final = outl.forward(H2_final)          # (N,)    -- scalar prediction

        # -- Build output DataFrame (JK-Net: H1 + H2 + scalar + flag) ---------
        # H1 captures 1-hop: "what do my direct contacts look like?"
        # H2 captures 2-hop: "what does my broader community look like?"
        # Both are novel vs CIDER; downstream RF selects the useful scale.
        emb_dict = {}
        for i in range(N_HIDDEN):
            emb_dict[f'gcn_h1_{i}'] = H1_final[:, i]
        for i in range(N_HIDDEN):
            emb_dict[f'gcn_h2_{i}'] = H2_final[:, i]
        emb_dict['gcn_pred']     = Yhat_final
        emb_dict['gcn_in_graph'] = 1.0
        gcn_df = pd.DataFrame(emb_dict, index=phones)
        gcn_df.index.name = 'phone_number'

        # ===== CALEB_GCN_DUMP =====
        def _dump(name, arr):
            print(f"CALEB_GCN_DUMP === {name}_BEGIN ===")
            print(f"{name} = np.array({np.array(arr).tolist()!r})")
            print(f"CALEB_GCN_DUMP === {name}_END ===")

        _dump("GCN_W0",       gcn1.W)
        _dump("GCN_W1",       gcn2.W)
        _dump("GCN_W2",       outl.W)
        _dump("GCN_B",        outl.b)
        _dump("SCALER_MEAN",  _scaler.mean_)
        _dump("SCALER_SCALE", _scaler.scale_)
        print("CALEB_GCN_DUMP === DONE ===")

        return gcn_df.fillna(0.0)

    def _col(self, df, candidates):
        """Return the first matching column name from candidates, or None."""
        for c in candidates:
            if df is not None and c in df.columns:
                return c
        return None
