
# ------ GCN Wealth Featurizer (CDR GCN.ipynb → submission) ----------
#
# Architecture: 2-layer GCN (Kipf & Welling, ICLR 2017)
#   Input (10 features) → GCNLayer(10→5, tanh) → LinearOutputLayer(5→1)
#
# Training target (two modes):
#   Primary  : log_consumption (real labels) when consumption DataFrame is passed.
#              Labeled set = phones appearing in consumption index AND the CDR graph.
#              Matches CDR GCN.ipynb cell 12 exactly.
#   Fallback : proxy target when consumption is None (holdout set).
#              log_mobiledata_days (r=0.634) if available, else active_day_fraction.
#              The graph propagates proxy signal to unlabeled nodes via homophily.
#
# Output: gcn_pred, gcn_in_graph  (matches CDR GCN.ipynb cell 13)
#   gcn_pred     — scalar predicted log-consumption per phone
#   gcn_in_graph — 1.0 for all CDR phones; downstream fillna(0) marks non-CDR phones
#
# Hyperparameters (match CDR GCN.ipynb cell 12):
#   lr=0.2, wd=0.025, N_HIDDEN=5, n_epochs=20000, PATIENCE=500
#
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import entropy as gcn_entropy
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class Featurizer:

    def name(self):
        return '' 
        'gcn_v1'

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
        # Fallback to all CDR rows if column is absent or yields empty result
        if type_col and cdr[type_col].dtype == object:
            call_mask = cdr[type_col].str.lower().str.contains('call', na=False)
            cdr_calls = cdr[call_mask] if call_mask.sum() > 0 else cdr
        else:
            cdr_calls = cdr

        # ── Build node index from ALL phones (callers + recipients) ──────────
        # Matches CDR GCN.ipynb cell 9
        phones = pd.Index(
            pd.concat([cdr[caller_col], cdr[recipient_col]]).dropna().unique()
        )
        p2i = {p: i for i, p in enumerate(phones)}
        N   = len(phones)

        # ── Weighted undirected adjacency (scipy sparse) ─────────────────────
        # Edge weight = log1p(call count per directed pair).
        # Bidirectional: A→B weight = log1p(A calls B) + log1p(B calls A).
        # tocsr() sums duplicate (i,j) entries automatically.
        ep = (cdr[[caller_col, recipient_col]]
              .dropna()
              .groupby([caller_col, recipient_col])
              .size()
              .reset_index(name='count'))
        si = np.array([p2i[p] for p in ep[caller_col]    if p in p2i])
        di = np.array([p2i[p] for p in ep[recipient_col] if p in p2i])
        wt = np.log1p(ep['count'].values.astype(float))   # log-compressed call count
        sa = np.concatenate([si, di])
        da = np.concatenate([di, si])
        wa = np.concatenate([wt, wt])
        A  = sp.coo_matrix((wa, (sa, da)), shape=(N, N)).tocsr()   # sums both directions

        # ── Renormalization trick: Â = D̃⁻¹/²(A + I)D̃⁻¹/² ──────────────────
        # Matches CDR GCN.ipynb cell 9
        A_tilde   = A + sp.eye(N)
        d_tilde   = np.array(A_tilde.sum(axis=1)).flatten()
        d_tilde   = np.maximum(d_tilde, 1e-10)   # guard against isolated nodes
        D_invroot = sp.diags(d_tilde ** -0.5)
        A_hat     = D_invroot @ A_tilde @ D_invroot   # sparse CSR

        # ── 10 node features for ALL N phones ────────────────────────────────
        # Matches CDR GCN.ipynb cell 10 (with schema-robust column detection).
        # Feature selection validated by |Pearson r| against log_consumption
        # on 618 labeled in-graph phones from the CIDER corpus.
        #
        #   Feature                   r     Source
        #   log_n_antennas          0.576   CDR — mobility proxy
        #   entropy_of_antennas     0.559   CDR — movement regularity
        #   log_n_contacts_call     0.584   CDR — voice social network size
        #   entropy_of_contacts_call 0.575  CDR — social diversity
        #   log_mobiledata_days     0.634   mobile_data — independent signal
        #   active_day_fraction     0.524   CDR — engagement
        #   log_total_duration      0.490   CDR — activity volume
        #   has_intl_calls          0.375   CDR — binary wealth indicator
        #   has_mobile_money        0.274   MM  — 67% of CDR phones have no MM
        #   mm_log_total            0.265   MM  — total sent amount
        FEAT_COLS = [
            'log_n_antennas', 'entropy_of_antennas',
            'log_n_contacts_call', 'entropy_of_contacts_call',
            'log_mobiledata_days',
            'active_day_fraction', 'log_total_duration',
            'has_intl_calls', 'has_mobile_money', 'mm_log_total'
        ]
        feat = pd.DataFrame(0.0, index=phones, columns=FEAT_COLS)

        caller_grp = cdr.groupby(caller_col)
        call_grp   = cdr_calls.groupby(caller_col)

        def _ent(series):
            cnt = series.value_counts(normalize=True)
            return float(gcn_entropy(cnt)) if len(cnt) > 0 else 0.0

        # 1. log_n_antennas — unique antennas used (mobility range)
        if ant_col:
            na = caller_grp[ant_col].nunique()
            na_in = na[na.index.isin(feat.index)]
            feat.loc[na_in.index, 'log_n_antennas'] = np.log1p(na_in.values)

            # 2. entropy_of_antennas — diversity of antenna usage
            ae = caller_grp[ant_col].apply(_ent)
            ae_in = ae[ae.index.isin(feat.index)]
            feat.loc[ae_in.index, 'entropy_of_antennas'] = ae_in.values

        # 3. log_n_contacts_call — unique voice call recipients
        nc = call_grp[recipient_col].nunique()
        nc_in = nc[nc.index.isin(feat.index)]
        feat.loc[nc_in.index, 'log_n_contacts_call'] = np.log1p(nc_in.values)

        # 4. entropy_of_contacts_call — diversity of call recipients
        ce = call_grp[recipient_col].apply(_ent)
        ce_in = ce[ce.index.isin(feat.index)]
        feat.loc[ce_in.index, 'entropy_of_contacts_call'] = ce_in.values

        # 5. log_mobiledata_days — days with any mobile data activity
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

        # 6. active_day_fraction — fraction of observation window with ≥1 outgoing event
        if dt_col:
            obs_days = max((cdr['_dt'].max() - cdr['_dt'].min()).days + 1, 1)
            active = caller_grp['_dt'].apply(lambda x: x.dt.date.nunique())
            act_in = active[active.index.isin(feat.index)]
            feat.loc[act_in.index, 'active_day_fraction'] = (act_in / obs_days).values

        # 7. log_total_duration — total voice call seconds
        if dur_col:
            tot_dur = call_grp[dur_col].sum()
            td_in = tot_dur[tot_dur.index.isin(feat.index)]
            feat.loc[td_in.index, 'log_total_duration'] = np.log1p(td_in.values)

        # 8. has_intl_calls — binary: placed ≥1 international call
        if intl_col:
            intl = (caller_grp[intl_col].max() > 0).astype(float)
            intl_in = intl[intl.index.isin(feat.index)]
            feat.loc[intl_in.index, 'has_intl_calls'] = intl_in.values

        # 9 & 10. Mobile money — has_mobile_money flag + log total sent amount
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

        # Standardize — same as CDR GCN.ipynb cell 10
        X_gcn = StandardScaler().fit_transform(feat.values.astype(float))
        X_gcn = np.nan_to_num(X_gcn, nan=0.0)   # guard NaN from zero-std columns

        # ── GCN building blocks ───────────────────────────────────────────────
        # Exact copies of CDR GCN.ipynb cell 11 (Kipf & Welling, gcn_from_scratch
        # convention). self._H, self._X, self._A, self._out keep their underscores:
        # class-internal cache attributes matching gcn_from_scratch.ipynb style.

        def glorot_init(nin, nout):
            sd = np.sqrt(6.0 / (nin + nout))
            return np.random.uniform(-sd, sd, size=(nout, nin))

        class GradDescentOptim:
            def __init__(self, lr, wd):
                self.lr = lr; self.wd = wd; self._out = None; self.bs = None
            @property
            def out(self): return self._out
            @out.setter
            def out(self, y): self._out = y

        class GCNLayer:
            def __init__(self, n_in, n_out, name=''):
                self.W = glorot_init(n_in, n_out)   # (n_out, n_in)
            def forward(self, A_hat, X):
                self._A = A_hat
                self._X = np.asarray(A_hat @ X).T   # (n_in, N)
                H = np.tanh(self.W @ self._X)
                self._H = H                          # (n_out, N)
                return H.T                           # (N, n_out)
            def backward(self, optim, update=True):
                dtanh     = 1.0 - self._H.T ** 2
                d2        = optim.out * dtanh
                self.grad = np.asarray(self._A @ d2) @ self.W
                optim.out = self.grad
                dW        = (d2.T @ self._X.T) / optim.bs
                dW_wd     = self.W * (optim.wd / optim.bs)
                if update:
                    self.W -= optim.lr * (dW + dW_wd)

        class LinearOutputLayer:
            def __init__(self, n_in, name=''):
                self.W = glorot_init(n_in, 1)   # (1, n_in)
                self.b = np.zeros(1)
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
                dW_wd           = self.W * (optim.wd / n_train)
                db              = float(dL[train_nodes].mean())
                if update:
                    self.W -= optim.lr * (dW + dW_wd)
                    self.b -= optim.lr * db

        # ── GCN training ──────────────────────────────────────────────────────
        # Two modes depending on whether consumption labels are available:
        #
        #   Real labels: log_consumption from consumption DataFrame (non-holdout set).
        #                Labeled set = phones in both consumption index and CDR graph.
        #                Matches CDR GCN.ipynb cell 12 exactly.
        #   Proxy labels (fallback for holdout): log_mobiledata_days (r=0.634)
        #                or active_day_fraction (r=0.524) if mobile_data unavailable.
        #                Graph homophily propagates proxy signal to unlabeled nodes.
        #
        # Hyperparameters match CDR GCN.ipynb cell 12:
        #   lr=0.2, wd=0.025, N_HIDDEN=5, PATIENCE=500, n_epochs=20000

        N_HIDDEN = 5

        # ── Label selection: real consumption (preferred) or proxy (fallback) ──
        # Matches CDR GCN.ipynb cell 12 when consumption is provided.
        # Falls back to proxy target for holdout phones where consumption is None.
        labeled_idx        = None
        Y_labeled          = None
        _using_consumption = False

        if consumption is not None and len(consumption) > 0:
            # Resolve log_consumption — accept pre-computed column or compute it
            if isinstance(consumption, pd.Series):
                # Server passed a bare Series — treat it as log_consumption directly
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
                # Align consumption index with CDR graph — matches Cell 12 exactly
                labeled_phones = [p for p in log_cons.index if p in p2i]
                if len(labeled_phones) >= 20:
                    labeled_idx        = np.array([p2i[p] for p in labeled_phones])
                    Y_labeled          = log_cons.loc[labeled_phones].values
                    _using_consumption = True

        if labeled_idx is None:
            # Fallback proxy: log_mobiledata_days (r=0.634), then active_day_fraction
            proxy_vals = feat['log_mobiledata_days'].values.copy()
            proxy_mask = proxy_vals > 0
            if proxy_mask.sum() < 20:
                proxy_vals = feat['active_day_fraction'].values.copy()
                proxy_mask = proxy_vals > 0
            labeled_idx = np.where(proxy_mask)[0]
            Y_labeled   = proxy_vals[labeled_idx]

        np.random.seed(42)
        gcn1 = GCNLayer(10, N_HIDDEN, name='L1')
        outl = LinearOutputLayer(N_HIDDEN, name='OUT')

        if len(labeled_idx) >= 20:
            opt = GradDescentOptim(lr=0.2, wd=0.025)

            if _using_consumption:
                # ── Real consumption labels: train on ALL labeled phones ────────
                # No val split — use 100% of supervision. L2 regularization
                # (wd=0.025) prevents overfitting; stop when training loss plateaus.
                outl.b[0] = float(Y_labeled.mean())
                prev_loss = np.inf
                es_count  = 0

                for _ in range(20000):
                    H1      = gcn1.forward(A_hat, X_gcn)
                    Yhat    = outl.forward(H1)
                    tr_loss = outl.mse(Yhat, Y_labeled, labeled_idx)
                    outl.backward(opt, Yhat, Y_labeled, labeled_idx, update=True)
                    gcn1.backward(opt, update=True)
                    if tr_loss < prev_loss - 1e-7:
                        prev_loss = tr_loss
                        es_count  = 0
                    else:
                        es_count += 1
                        if es_count >= 500:
                            break

            else:
                # ── Proxy labels: 80/20 val split + val-loss early stopping ────
                tr_rel, te_rel = train_test_split(
                    np.arange(len(labeled_idx)), test_size=0.2, random_state=42
                )
                train_nodes = labeled_idx[tr_rel]
                test_nodes  = labeled_idx[te_rel]
                Y_train     = Y_labeled[tr_rel]
                Y_test      = Y_labeled[te_rel]

                outl.b[0] = float(Y_train.mean())
                best_loss = np.inf
                best_W0   = gcn1.W.copy(); best_W1 = outl.W.copy(); best_b = outl.b.copy()
                es_count  = 0

                for _ in range(20000):
                    H1   = gcn1.forward(A_hat, X_gcn)
                    Yhat = outl.forward(H1)

                    te_loss = outl.mse(Yhat, Y_test, test_nodes)
                    outl.backward(opt, Yhat, Y_train, train_nodes, update=True)
                    gcn1.backward(opt, update=True)

                    if te_loss < best_loss:
                        best_loss = te_loss
                        best_W0 = gcn1.W.copy(); best_W1 = outl.W.copy(); best_b = outl.b.copy()
                        es_count = 0
                    else:
                        es_count += 1
                        if es_count >= 500:
                            break

                # Restore best weights (matches CDR GCN.ipynb cell 12)
                gcn1.W = best_W0; outl.W = best_W1; outl.b = best_b

        # ── Final forward pass (mirrors CDR GCN.ipynb cell 12 / cell 13) ───────
        # Architecture is 10 → 5 (tanh) → 1 (linear): single scalar output per phone.
        H1_final   = gcn1.forward(A_hat, X_gcn)   # (N, 5)
        Yhat_final = outl.forward(H1_final)        # (N,)

        # ── Build output DataFrame ────────────────────────────────────────────
        gcn_df = pd.DataFrame({
            'gcn_pred':     Yhat_final,
            'gcn_in_graph': 1.0
        }, index=phones)
        gcn_df.index.name = 'phone_number'

        return gcn_df.fillna(0.0)

    def _col(self, df, candidates):
        """Return the first matching column name from candidates, or None."""
        for c in candidates:
            if df is not None and c in df.columns:
                return c
        return None
