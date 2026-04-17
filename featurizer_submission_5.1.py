
# ------ GCN Wealth Featurizer v2 (featurizer_submission_6.py) ----------
#
# Architecture: 1-hop GCN (Kipf & Welling, ICLR 2017)
#   Input (11 features) → GCNLayer(11→16, tanh) → LinearOutputLayer(16→1)
#
# Changes from submission_5:
#   - N_HIDDEN 5 → 16 (richer embedding, matches spectral submission's 16 dims)
#   - Output: H1 embedding (16-D) instead of scalar gcn_pred (avoids info collapse)
#   - Optimizer: Adam (lr=0.001) instead of SGD (lr=0.2) — converges in ~1k epochs
#   - Training: unified 80/20 val-loss early stopping for both real labels and proxy
#   - Node features: added log_in_degree (11th feature — recipient centrality)
#   - Consumption labels used when provided by server (real label training mode)
#   - Proxy fallback: log_mobiledata_days (r=0.634) or active_day_fraction (r=0.524)
#
# Output: gcn_emb_0 … gcn_emb_15, gcn_in_graph
#   gcn_emb_*    — 16-D learned graph embedding per phone (H1 hidden layer)
#   gcn_in_graph — 1.0 for all CDR phones; fillna(0) marks non-CDR phones
#
# Hyperparameters:
#   lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.01
#   N_HIDDEN=16, max_epochs=5000, PATIENCE=200
#
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import entropy as gcn_entropy
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class Featurizer:

    def name(self):
        return 'gcn_v2'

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

        # ── Schema detection ─────────────────────────────────────────────────
        caller_col    = self._col(cdr, ['caller_msisdn', 'caller_id', 'phone_number'])
        recipient_col = self._col(cdr, ['recipient_msisdn', 'recipient_id', 'callee_msisdn'])
        dt_col        = self._col(cdr, ['datetime', 'timestamp', 'date'])
        dur_col       = self._col(cdr, ['duration'])
        intl_col      = self._col(cdr, ['international'])
        ant_col       = self._col(cdr, ['caller_antenna_id', 'antenna_id', 'site_id'])
        type_col      = self._col(cdr, ['txn_type', 'call_type', 'type'])

        if caller_col is None or recipient_col is None:
            return pd.DataFrame()

        # ── Pre-process CDR ───────────────────────────────────────────────────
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

        # ── Build node index from ALL phones (callers + recipients) ──────────
        phones = pd.Index(
            pd.concat([cdr[caller_col], cdr[recipient_col]]).dropna().unique()
        )
        p2i = {p: i for i, p in enumerate(phones)}
        N   = len(phones)

        # ── Weighted undirected adjacency (scipy sparse) ─────────────────────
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

        # ── Renormalization trick: Â = D̃⁻¹/²(A + I)D̃⁻¹/² ──────────────────
        A_tilde   = A + sp.eye(N)
        d_tilde   = np.array(A_tilde.sum(axis=1)).flatten()
        d_tilde   = np.maximum(d_tilde, 1e-10)
        D_invroot = sp.diags(d_tilde ** -0.5)
        A_hat     = D_invroot @ A_tilde @ D_invroot

        # ── 11 node features for ALL N phones ────────────────────────────────
        # Feature                     r     Source
        # log_n_antennas           0.576   CDR — mobility proxy
        # entropy_of_antennas      0.559   CDR — movement regularity
        # log_n_contacts_call      0.584   CDR — voice social network size
        # entropy_of_contacts_call 0.575   CDR — social diversity
        # log_mobiledata_days      0.634   mobile_data — independent signal
        # active_day_fraction      0.524   CDR — engagement
        # log_total_duration       0.490   CDR — activity volume
        # has_intl_calls           0.375   CDR — binary wealth indicator
        # has_mobile_money         0.274   MM  — 67% of CDR phones have no MM
        # mm_log_total             0.265   MM  — total sent amount
        # log_in_degree            ~0.30   CDR — recipient centrality (NEW)
        FEAT_COLS = [
            'log_n_antennas', 'entropy_of_antennas',
            'log_n_contacts_call', 'entropy_of_contacts_call',
            'log_mobiledata_days',
            'active_day_fraction', 'log_total_duration',
            'has_intl_calls', 'has_mobile_money', 'mm_log_total',
            'log_in_degree'
        ]
        N_FEAT = len(FEAT_COLS)   # 11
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

        # 3. log_n_contacts_call
        nc = call_grp[recipient_col].nunique()
        nc_in = nc[nc.index.isin(feat.index)]
        feat.loc[nc_in.index, 'log_n_contacts_call'] = np.log1p(nc_in.values)

        # 4. entropy_of_contacts_call
        ce = call_grp[recipient_col].apply(_ent)
        ce_in = ce[ce.index.isin(feat.index)]
        feat.loc[ce_in.index, 'entropy_of_contacts_call'] = ce_in.values

        # 5. log_mobiledata_days
        if mobile_data is not None and len(mobile_data) > 0:
            md_caller = self._col(mobile_data, ['caller_id', 'phone_number', 'msisdn'])
            md_dt_col = self._col(mobile_data, ['timestamp', 'datetime', 'date'])
            if md_caller and md_dt_col:
                mdata = mobile_data.copy()
                mdata['_dt'] = pd.to_datetime(mdata[md_dt_col], errors='coerce')
                md = mdata.groupby(md_caller)['_dt'].apply(
                    lambda x: x.dt.date.nunique()
                )
                md_in = md[md.index.isin(feat.index)]
                feat.loc[md_in.index, 'log_mobiledata_days'] = np.log1p(md_in.values)

        # 6. active_day_fraction
        if dt_col:
            obs_days = max((cdr['_dt'].max() - cdr['_dt'].min()).days + 1, 1)
            active = caller_grp['_dt'].apply(lambda x: x.dt.date.nunique())
            act_in = active[active.index.isin(feat.index)]
            feat.loc[act_in.index, 'active_day_fraction'] = (act_in / obs_days).values

        # 7. log_total_duration
        if dur_col:
            tot_dur = call_grp[dur_col].sum()
            td_in = tot_dur[tot_dur.index.isin(feat.index)]
            feat.loc[td_in.index, 'log_total_duration'] = np.log1p(td_in.values)

        # 8. has_intl_calls
        if intl_col:
            intl = (caller_grp[intl_col].max() > 0).astype(float)
            intl_in = intl[intl.index.isin(feat.index)]
            feat.loc[intl_in.index, 'has_intl_calls'] = intl_in.values

        # 9 & 10. Mobile money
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

        # 11. log_in_degree — unique callers who called this phone (recipient centrality)
        in_deg = cdr.groupby(recipient_col)[caller_col].nunique()
        in_deg_in = in_deg[in_deg.index.isin(feat.index)]
        feat.loc[in_deg_in.index, 'log_in_degree'] = np.log1p(in_deg_in.values)

        # Standardize
        X_gcn = StandardScaler().fit_transform(feat.values.astype(float))
        X_gcn = np.nan_to_num(X_gcn, nan=0.0)

        # ── GCN building blocks ───────────────────────────────────────────────

        def glorot_init(nin, nout):
            sd = np.sqrt(6.0 / (nin + nout))
            return np.random.uniform(-sd, sd, size=(nout, nin))

        class AdamOptim:
            def __init__(self, lr=0.001, wd=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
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
                dtanh     = 1.0 - self._H.T ** 2
                d2        = optim.out * dtanh
                self.grad = np.asarray(self._A @ d2) @ self.W
                optim.out = self.grad
                dW        = (d2.T @ self._X.T) / optim.bs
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

        # ── GCN training ──────────────────────────────────────────────────────
        # Mode A (preferred): real log_consumption labels when consumption is passed.
        #   Labeled set = phones appearing in consumption index AND CDR graph.
        # Mode B (fallback): proxy target when consumption is None.
        #   log_mobiledata_days (r=0.634) if available, else active_day_fraction.
        # Both modes use 80/20 val split + val-loss early stopping with Adam.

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
            # Proxy fallback
            proxy_vals = feat['log_mobiledata_days'].values.copy()
            proxy_mask = proxy_vals > 0
            if proxy_mask.sum() < 20:
                proxy_vals = feat['active_day_fraction'].values.copy()
                proxy_mask = proxy_vals > 0
            labeled_idx = np.where(proxy_mask)[0]
            Y_labeled   = proxy_vals[labeled_idx]

        np.random.seed(42)
        gcn1 = GCNLayer(N_FEAT, N_HIDDEN)
        outl = LinearOutputLayer(N_HIDDEN)

        if len(labeled_idx) >= 20:
            opt = AdamOptim(lr=0.001, wd=0.01)

            # Unified 80/20 val split + val-loss early stopping for both modes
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
            best_W1    = outl.W.copy()
            best_b     = outl.b.copy()
            es_count   = 0

            for _ in range(5000):
                H1   = gcn1.forward(A_hat, X_gcn)
                Yhat = outl.forward(H1)

                te_loss = outl.mse(Yhat, Y_test, test_nodes)
                outl.backward(opt, Yhat, Y_train, train_nodes, update=True)
                gcn1.backward(opt, update=True)
                opt.step()   # increment t for Adam bias correction

                if te_loss < best_loss:
                    best_loss = te_loss
                    best_W0   = gcn1.W.copy()
                    best_W1   = outl.W.copy()
                    best_b    = outl.b.copy()
                    es_count  = 0
                else:
                    es_count += 1
                    if es_count >= 200:
                        break

            gcn1.W = best_W0
            outl.W = best_W1
            outl.b = best_b

        # ── Final forward pass — return H1 embeddings (16-D) ─────────────────
        # Returning H1 instead of the scalar projection gives downstream models
        # 16 complementary graph-structural features rather than one noisy scalar.
        H1_final = gcn1.forward(A_hat, X_gcn)   # (N, 16)

        emb_dict = {f'gcn_emb_{i}': H1_final[:, i] for i in range(N_HIDDEN)}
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
