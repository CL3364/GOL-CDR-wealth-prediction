
# ------ GCN + Usage Featurizer (featurizer_submission_6.py) ----------
#
# Combines featurizer_submission_3 (behavioral features) with
# featurizer_submission_5.1 (gcn_v2) into a single unified featurizer.
#
# Output (33 columns):
#   16 direct behavioral features (from submission_3 logic):
#     cdr_log_n_calls, cdr_active_day_fraction, cdr_log_n_unique_contacts,
#     max_gap_normalized, cdr_log_total_duration, cdr_log_mean_call_duration,
#     cdr_call_fraction, cdr_burstiness, has_intl_calls,
#     regular_contact_loss,
#     has_mobile_money, mm_log_avg_amount, mm_large_payment_ratio, mm_log_n_txn,
#     log_mdata_volume, mdata_burstiness
#   16 GCN H1 embeddings (gcn_emb_0 ... gcn_emb_15)
#   1  gcn_in_graph flag
#
# GCN architecture: 22 node features → 16 hidden (tanh, 1-hop GCN)
#   The 22 features = 11 original (gcn_v2) + 11 new from sub3 that are
#   genuinely absent from the original 11. Adding sub3 features to the GCN
#   node matrix lets the GCN aggregate "my neighbors' burstiness", "my
#   neighbors' contact churn", etc. — network-level signals CIDER cannot derive.
#
# GCN training: Adam (lr=0.001, wd=0.01), 80/20 val split, patience=200,
#   max 5000 epochs. Returns empty DataFrame if consumption is not provided.
#
# Why these two are complementary:
#   sub3 features: individual-level behavioral signals (what does THIS phone do?)
#   GCN embeddings: neighborhood-aggregated signals (what does THIS phone's
#     network look like?) — captures homophily / wealth clustering
#
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import entropy as gcn_entropy
from sklearn.preprocessing import StandardScaler


def _max_silence_gap(active_dates_set, all_dates):
    """Longest consecutive run of days with no CDR activity."""
    gap = cur = 0
    for d in all_dates:
        if d in active_dates_set:
            gap = max(gap, cur)
            cur = 0
        else:
            cur += 1
    return max(gap, cur)


SUB3_COLS = [
    'cdr_log_n_calls',             # log1p(total CDR events, calls + texts)
    'cdr_active_day_fraction',     # fraction of days with ≥1 event
    'cdr_log_n_unique_contacts',   # log1p(unique contacts)
    'max_gap_normalized',          # longest silence gap × events/day
    'cdr_log_total_duration',      # log1p(total call seconds)
    'cdr_log_mean_call_duration',  # log1p(mean call duration)
    'cdr_call_fraction',           # calls / (calls + texts)
    'cdr_burstiness',              # CV of daily event counts (std/mean)
    'has_intl_calls',              # binary: any international call
    'regular_contact_loss',        # fraction of H1 regular contacts lost in H2
    'has_mobile_money',            # binary: any MM transaction
    'mm_log_avg_amount',           # mean(log1p(amount)) per transaction
    'mm_large_payment_ratio',      # max(log_amt) / mean(log_amt) — lump-sum detector
    'mm_log_n_txn',                # log1p(number of MM transactions)
    'log_mdata_volume',            # log1p(total data volume or active days)
    'mdata_burstiness',            # CV of log1p daily data volume
]

# 11 sub3 features that are NEW vs the original GCN node features.
# These are added to the GCN node feature matrix so the GCN can aggregate
# neighborhood versions of them (e.g., "my neighbors' burstiness").
GCN_NEW_COLS = [
    'cdr_log_n_calls',             # total events (texts+calls) — GCN has calls-only duration
    'max_gap_normalized',          # silence gap — new
    'cdr_log_mean_call_duration',  # per-call avg — GCN has total only
    'cdr_call_fraction',           # call vs text ratio — new
    'cdr_burstiness',              # temporal irregularity — new
    'regular_contact_loss',        # H1→H2 social churn — new
    'mm_log_avg_amount',           # per-txn scale — GCN has mm_log_total (sum)
    'mm_large_payment_ratio',      # lump-sum detector — new
    'mm_log_n_txn',                # transaction count — new
    'log_mdata_volume',            # data volume — GCN has log_mobiledata_days (days)
    'mdata_burstiness',            # data rhythm — new
]


class Featurizer:

    def name(self):
        return 'gcn_usage'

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

        all_callers = sorted(cdr[caller_col].dropna().unique())

        # ── Submission-3 behavioral features (for caller phones) ─────────────
        sub3 = pd.DataFrame(
            0.0,
            index=pd.Index(all_callers, name='phone_number'),
            columns=SUB3_COLS
        )

        caller_grp_all = cdr.groupby(caller_col)
        call_grp       = cdr_calls.groupby(caller_col)

        # ── CDR behavioral features ───────────────────────────────────────────

        # cdr_log_n_calls — total CDR events (calls + texts)
        total_events = caller_grp_all.size().reindex(all_callers).fillna(0)
        sub3['cdr_log_n_calls'] = np.log1p(total_events.values)

        # cdr_log_n_unique_contacts — unique voice call recipients
        nc = call_grp[recipient_col].nunique().reindex(all_callers).fillna(0)
        sub3['cdr_log_n_unique_contacts'] = np.log1p(nc.values)

        # cdr_log_total_duration and cdr_log_mean_call_duration
        if dur_col:
            n_calls_user  = call_grp.size().reindex(all_callers).fillna(0)
            dur_sum_user  = call_grp[dur_col].sum().reindex(all_callers).fillna(0)
            dur_mean_user = (dur_sum_user / n_calls_user.clip(lower=1))
            sub3['cdr_log_total_duration']     = np.log1p(dur_sum_user.values)
            sub3['cdr_log_mean_call_duration'] = np.log1p(dur_mean_user.values)

        # cdr_call_fraction — voice calls / all CDR events
        n_calls_total = call_grp.size().reindex(all_callers).fillna(0)
        sub3['cdr_call_fraction'] = (n_calls_total / (total_events + 1e-9)).values

        # has_intl_calls
        if intl_col:
            intl = (caller_grp_all[intl_col].max() > 0).astype(float)
            sub3['has_intl_calls'] = intl.reindex(all_callers).fillna(0).values

        # cdr_active_day_fraction, cdr_burstiness, max_gap_normalized
        # — all require daily activity counts over the full observation window
        if dt_col:
            cdr['_date'] = cdr['_dt'].dt.normalize()
            min_date     = cdr['_dt'].min().normalize()
            max_date     = cdr['_dt'].max().normalize()
            all_dates    = pd.date_range(min_date, max_date, freq='D')
            n_days       = max(len(all_dates), 1)
            all_dates_s  = set(all_dates)  # for gap computation

            # Per-user active date sets
            active_dates_by_user = (
                cdr.groupby(caller_col)['_date'].apply(set)
            )
            # Per-user daily event counts (dict of {user: array of counts})
            daily_counts = (
                cdr.groupby([caller_col, '_date']).size()
            )

            adf_vals  = np.zeros(len(all_callers))
            bur_vals  = np.zeros(len(all_callers))
            gap_vals  = np.zeros(len(all_callers))

            for i, user in enumerate(all_callers):
                active_ds = active_dates_by_user.get(user, set())
                n_active  = len(active_ds)
                adf_vals[i] = n_active / n_days

                # Gap
                gap = _max_silence_gap(active_ds, all_dates)

                if user in daily_counts.index.get_level_values(0):
                    counts = daily_counts[user].values.astype(float)
                    total  = counts.sum()
                    mean   = total / n_days   # padded mean over full window
                    # Variance: E[x²] computed over full window (inactive days = 0)
                    sum_sq = np.sum(counts ** 2)
                    var    = sum_sq / n_days - mean ** 2
                    std    = np.sqrt(max(var, 0.0))
                else:
                    mean = 0.0
                    std  = 0.0

                bur_vals[i] = std / (mean + 1e-9)
                gap_vals[i] = gap * mean   # gap days × mean events/day

            sub3['cdr_active_day_fraction'] = adf_vals
            sub3['cdr_burstiness']          = bur_vals
            sub3['max_gap_normalized']      = gap_vals

        # ── Social feature: regular_contact_loss ─────────────────────────────
        # Fraction of H1 "regular" contacts (≥2 calls) that vanish in H2.
        # High loss → social disruption or economic shock.
        if dt_col:
            mid_dt  = cdr['_dt'].min() + pd.Timedelta(
                days=(cdr['_dt'].max() - cdr['_dt'].min()).days // 2
            )
            h1_cdr  = cdr[cdr['_dt'] <  mid_dt]
            h2_cdr  = cdr[cdr['_dt'] >= mid_dt]

            # Regular contacts in H1: called ≥2 times
            h1_cc         = h1_cdr.groupby([caller_col, recipient_col]).size()
            h2_contacts   = h2_cdr.groupby(caller_col)[recipient_col].apply(set)

            rcl_vals = []
            for user in all_callers:
                if user in h1_cc.index.get_level_values(0):
                    user_h1 = h1_cc[user]
                    reg_set = set(user_h1[user_h1 >= 2].index)
                else:
                    reg_set = set()
                h2s = h2_contacts.get(user, set())
                rcl_vals.append(
                    len(reg_set - h2s) / len(reg_set) if reg_set else 0.0
                )
            sub3['regular_contact_loss'] = rcl_vals

        # ── Mobile money features ─────────────────────────────────────────────
        if mobile_money is not None and len(mobile_money) > 0:
            mm_caller = self._col(mobile_money, ['caller_id', 'sender_msisdn', 'phone_number'])
            mm_amt    = self._col(mobile_money, ['amount'])
            if mm_caller and mm_amt:
                mm             = mobile_money.copy()
                mm['_lamt']    = np.log1p(
                    pd.to_numeric(mm[mm_amt], errors='coerce').fillna(0.0)
                )
                mm_grp         = mm.groupby(mm_caller)
                mm_has         = set(mm_grp.size().index)
                mm_avg         = mm_grp['_lamt'].mean().reindex(all_callers).fillna(0)
                mm_mx          = mm_grp['_lamt'].max().reindex(all_callers).fillna(0)
                mm_n           = mm_grp.size().reindex(all_callers).fillna(0)

                sub3['has_mobile_money']       = [1.0 if u in mm_has else 0.0
                                                  for u in all_callers]
                sub3['mm_log_avg_amount']      = mm_avg.values
                sub3['mm_large_payment_ratio'] = (mm_mx / (mm_avg + 1e-9)).values
                sub3['mm_log_n_txn']           = np.log1p(mm_n.values)

        # ── Mobile data features ──────────────────────────────────────────────
        if mobile_data is not None and len(mobile_data) > 0:
            md_id_col  = self._col(mobile_data,
                                   ['subscriber_id', 'caller_id', 'phone_number', 'msisdn'])
            md_vol_col = self._col(mobile_data, ['volume', 'data_volume', 'bytes', 'mb_used'])
            md_dt_col  = self._col(mobile_data, ['datetime', 'timestamp', 'date'])

            if md_id_col and md_dt_col:
                md      = mobile_data.copy()
                md['_dt2'] = pd.to_datetime(md[md_dt_col], errors='coerce')
                md['_d2']  = md['_dt2'].dt.normalize()

                if md_vol_col:
                    # Full volume features
                    md[md_vol_col] = pd.to_numeric(md[md_vol_col], errors='coerce').fillna(0.0)
                    total_vol      = md.groupby(md_id_col)[md_vol_col].sum()
                    sub3['log_mdata_volume'] = np.log1p(
                        total_vol.reindex(all_callers).fillna(0).values
                    )

                    # mdata_burstiness: CV of log1p daily volume
                    md_dates = pd.date_range(
                        md['_dt2'].min().normalize(), md['_dt2'].max().normalize(), freq='D'
                    )
                    daily_md = (
                        md.groupby([md_id_col, '_d2'])[md_vol_col].sum()
                        .unstack(fill_value=0)
                        .reindex(columns=md_dates, fill_value=0)
                    )
                    for user in daily_md.index:
                        if user in sub3.index:
                            log_s = np.log1p(daily_md.loc[user].values.astype(float))
                            burst = float(log_s.std() / (log_s.mean() + 1e-9))
                            sub3.at[user, 'mdata_burstiness'] = burst
                else:
                    # Fallback: count active days as proxy for volume
                    n_days_md = md.groupby(md_id_col)['_d2'].nunique()
                    sub3['log_mdata_volume'] = np.log1p(
                        n_days_md.reindex(all_callers).fillna(0).values
                    )

        # ── Build phone index (callers + recipients) ──────────────────────────
        phones = pd.Index(
            pd.concat([cdr[caller_col], cdr[recipient_col]]).dropna().unique()
        )
        p2i = {p: i for i, p in enumerate(phones)}
        N   = len(phones)

        # ── Weighted undirected adjacency + renormalization ───────────────────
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

        A_tilde   = A + sp.eye(N)
        d_tilde   = np.maximum(np.array(A_tilde.sum(axis=1)).flatten(), 1e-10)
        D_invroot = sp.diags(d_tilde ** -0.5)
        A_hat     = D_invroot @ A_tilde @ D_invroot

        # ── 22 GCN node features ──────────────────────────────────────────────
        # 11 original (gcn_v2) + 11 new from sub3 not already present.
        # New features give the GCN access to neighborhood aggregates of:
        #   temporal patterns (burstiness, gap), social churn, MM transaction
        #   characteristics, and data usage — all absent from CIDER.
        GCN_FEAT_COLS = [
            # --- Original 11 (gcn_v2) ---
            'log_n_antennas', 'entropy_of_antennas',
            'log_n_contacts_call', 'entropy_of_contacts_call',
            'log_mobiledata_days',
            'active_day_fraction', 'log_total_duration',
            'has_intl_calls', 'has_mobile_money', 'mm_log_total',
            'log_in_degree',
            # --- New 11 from sub3 ---
            'cdr_log_n_calls', 'max_gap_normalized',
            'cdr_log_mean_call_duration', 'cdr_call_fraction',
            'cdr_burstiness', 'regular_contact_loss',
            'mm_log_avg_amount', 'mm_large_payment_ratio', 'mm_log_n_txn',
            'log_mdata_volume', 'mdata_burstiness',
        ]
        N_FEAT = len(GCN_FEAT_COLS)   # 22
        feat   = pd.DataFrame(0.0, index=phones, columns=GCN_FEAT_COLS)

        caller_grp = cdr.groupby(caller_col)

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
        nc2 = call_grp[recipient_col].nunique()
        nc2_in = nc2[nc2.index.isin(feat.index)]
        feat.loc[nc2_in.index, 'log_n_contacts_call'] = np.log1p(nc2_in.values)

        # 4. entropy_of_contacts_call
        ce = call_grp[recipient_col].apply(_ent)
        ce_in = ce[ce.index.isin(feat.index)]
        feat.loc[ce_in.index, 'entropy_of_contacts_call'] = ce_in.values

        # 5. log_mobiledata_days
        if mobile_data is not None and len(mobile_data) > 0:
            md_caller = self._col(mobile_data, ['caller_id', 'subscriber_id',
                                                'phone_number', 'msisdn'])
            md_dt_col2 = self._col(mobile_data, ['timestamp', 'datetime', 'date'])
            if md_caller and md_dt_col2:
                mdata = mobile_data.copy()
                mdata['_dt'] = pd.to_datetime(mdata[md_dt_col2], errors='coerce')
                md2 = mdata.groupby(md_caller)['_dt'].apply(
                    lambda x: x.dt.date.nunique()
                )
                md2_in = md2[md2.index.isin(feat.index)]
                feat.loc[md2_in.index, 'log_mobiledata_days'] = np.log1p(md2_in.values)

        # 6. active_day_fraction
        if dt_col:
            obs_days2 = max((cdr['_dt'].max() - cdr['_dt'].min()).days + 1, 1)
            active2   = caller_grp['_dt'].apply(lambda x: x.dt.date.nunique())
            act2_in   = active2[active2.index.isin(feat.index)]
            feat.loc[act2_in.index, 'active_day_fraction'] = (act2_in / obs_days2).values

        # 7. log_total_duration
        if dur_col:
            tot_dur  = call_grp[dur_col].sum()
            td_in    = tot_dur[tot_dur.index.isin(feat.index)]
            feat.loc[td_in.index, 'log_total_duration'] = np.log1p(td_in.values)

        # 8. has_intl_calls
        if intl_col:
            intl2    = (caller_grp[intl_col].max() > 0).astype(float)
            intl2_in = intl2[intl2.index.isin(feat.index)]
            feat.loc[intl2_in.index, 'has_intl_calls'] = intl2_in.values

        # 9 & 10. Mobile money: has_mobile_money + mm_log_total
        if mobile_money is not None and len(mobile_money) > 0:
            mm_caller2 = self._col(mobile_money,
                                   ['caller_id', 'sender_msisdn', 'phone_number'])
            mm_amt2    = self._col(mobile_money, ['amount'])
            if mm_caller2 and mm_amt2:
                mm2             = mobile_money.copy()
                mm2['_amt']     = pd.to_numeric(mm2[mm_amt2], errors='coerce').fillna(0.0)
                mm2['_log_amt'] = np.log1p(mm2['_amt'])
                mm2_grp         = mm2.groupby(mm_caller2)
                mm2_has         = mm2_grp.size().index
                feat.loc[feat.index.isin(mm2_has), 'has_mobile_money'] = 1.0
                mm2_tot         = mm2_grp['_log_amt'].sum()
                mm2_tot_g       = mm2_tot[mm2_tot.index.isin(feat.index)]
                feat.loc[mm2_tot_g.index, 'mm_log_total'] = mm2_tot_g.values

        # 11. log_in_degree
        in_deg    = cdr.groupby(recipient_col)[caller_col].nunique()
        in_deg_in = in_deg[in_deg.index.isin(feat.index)]
        feat.loc[in_deg_in.index, 'log_in_degree'] = np.log1p(in_deg_in.values)

        # 12–22. Copy the 11 new sub3 features into the GCN node matrix
        # (caller phones get computed values; recipient-only phones keep 0.0)
        for col in GCN_NEW_COLS:
            caller_vals = sub3[col]
            phones_with_data = feat.index[feat.index.isin(caller_vals.index)]
            feat.loc[phones_with_data, col] = caller_vals.reindex(phones_with_data).values

        # Standardize all 22 features
        X_gcn = StandardScaler().fit_transform(feat.values.astype(float))
        X_gcn = np.nan_to_num(X_gcn, nan=0.0)

        # ── GCN building blocks (gcn_v2 architecture) ─────────────────────────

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
            def step(self): self.t += 1

        class GCNLayer:
            def __init__(self, n_in, n_out):
                self.W  = glorot_init(n_in, n_out)
                self.mW = np.zeros_like(self.W)
                self.vW = np.zeros_like(self.W)
            def forward(self, A_hat, X):
                self._A = A_hat
                self._X = np.asarray(A_hat @ X).T   # (n_in, N)
                H       = np.tanh(self.W @ self._X)
                self._H = H                          # (n_out, N)
                return H.T                           # (N, n_out)
            def backward(self, optim, update=True):
                dtanh     = 1.0 - self._H.T ** 2
                d2        = optim.out * dtanh
                self.grad = np.asarray(self._A @ d2) @ self.W
                optim.out = self.grad
                dW        = (d2.T @ self._X.T) / optim.bs
                if update:
                    t = max(optim.t, 1)
                    self.mW = optim.beta1 * self.mW + (1 - optim.beta1) * dW
                    self.vW = optim.beta2 * self.vW + (1 - optim.beta2) * dW ** 2
                    mW_hat  = self.mW / (1 - optim.beta1 ** t)
                    vW_hat  = self.vW / (1 - optim.beta2 ** t)
                    self.W -= optim.lr * mW_hat / (np.sqrt(vW_hat) + optim.eps)
                    self.W -= optim.lr * optim.wd * self.W   # AdamW decoupled decay

        class LinearOutputLayer:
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
                dW  = (dL[train_nodes].reshape(1, -1) @ self._H[train_nodes]) / n_train
                db  = float(dL[train_nodes].mean())
                if update:
                    t = max(optim.t, 1)
                    self.mW = optim.beta1 * self.mW + (1 - optim.beta1) * dW
                    self.vW = optim.beta2 * self.vW + (1 - optim.beta2) * dW ** 2
                    mW_hat  = self.mW / (1 - optim.beta1 ** t)
                    vW_hat  = self.vW / (1 - optim.beta2 ** t)
                    self.W -= optim.lr * mW_hat / (np.sqrt(vW_hat) + optim.eps)
                    self.W -= optim.lr * optim.wd * self.W
                    self.mb = optim.beta1 * self.mb + (1 - optim.beta1) * db
                    self.vb = optim.beta2 * self.vb + (1 - optim.beta2) * db ** 2
                    mb_hat  = self.mb / (1 - optim.beta1 ** t)
                    vb_hat  = self.vb / (1 - optim.beta2 ** t)
                    self.b -= optim.lr * mb_hat / (np.sqrt(vb_hat) + optim.eps)

        # ── Label resolution ──────────────────────────────────────────────────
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

        # ── GCN training (gcn_v2: Adam, 80/20 val split, patience=200) ────────
        N_HIDDEN = 16

        np.random.seed(42)
        gcn1 = GCNLayer(N_FEAT, N_HIDDEN)   # 22 → 16
        outl = LinearOutputLayer(N_HIDDEN)

        if len(labeled_idx) >= 20:
            opt    = AdamOptim(lr=0.001, wd=0.01)
            rng    = np.random.default_rng(42)
            idx_all = np.arange(len(labeled_idx))
            rng.shuffle(idx_all)
            split  = int(len(idx_all) * 0.8)
            tr_rel, te_rel = idx_all[:split], idx_all[split:]
            train_nodes = labeled_idx[tr_rel]
            test_nodes  = labeled_idx[te_rel]
            Y_train     = Y_labeled[tr_rel]
            Y_test      = Y_labeled[te_rel]

            outl.b[0] = float(Y_train.mean())
            best_loss = np.inf
            best_W0   = gcn1.W.copy()
            best_W1   = outl.W.copy()
            best_b    = outl.b.copy()
            es_count  = 0

            for _ in range(5000):
                H1   = gcn1.forward(A_hat, X_gcn)
                Yhat = outl.forward(H1)

                te_loss = outl.mse(Yhat, Y_test, test_nodes)
                outl.backward(opt, Yhat, Y_train, train_nodes, update=True)
                gcn1.backward(opt, update=True)
                opt.step()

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

        # ── Final forward pass: H1 embeddings ────────────────────────────────
        H1_final = gcn1.forward(A_hat, X_gcn)   # (N, 16)

        # ── Build output DataFrame ────────────────────────────────────────────
        # sub3 features: caller phones have computed values; recipient-only
        # phones that are not in all_callers get 0.0 via reindex.
        sub3_full = sub3.reindex(phones, fill_value=0.0)

        gcn_embs = pd.DataFrame(
            {f'gcn_emb_{i}': H1_final[:, i] for i in range(N_HIDDEN)},
            index=phones
        )
        gcn_embs['gcn_in_graph'] = 1.0

        result = pd.concat([sub3_full, gcn_embs], axis=1)
        result.index.name = 'phone_number'

        return result.fillna(0.0)

    def _col(self, df, candidates):
        """Return the first matching column name from candidates, or None."""
        for c in candidates:
            if df is not None and c in df.columns:
                return c
        return None
