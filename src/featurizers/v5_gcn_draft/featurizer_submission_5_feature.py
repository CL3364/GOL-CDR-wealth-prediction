
# ------ Direct Feature Featurizer (CDR GCN.ipynb → submission, GCN removed) ------
#
# Features (10):
#   log_n_antennas, entropy_of_antennas,
#   log_n_contacts_call, entropy_of_contacts_call,
#   log_mobiledata_days,
#   active_day_fraction, log_total_duration,
#   has_intl_calls, has_mobile_money, mm_log_total
#
# Returns the 10 node features directly without GCN propagation.
#
import numpy as np
import pandas as pd
from scipy.stats import entropy as _entropy


class Featurizer:

    def name(self):
        return 'gcn_feat_only'

    def featurize(
        self,
        cdr=None,
        mobile_money=None,
        mobile_data=None,
        recharges=None,
        antennas=None,
        shapefiles=None,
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

        # ── 10 node features for ALL N phones ────────────────────────────────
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
            return float(_entropy(cnt)) if len(cnt) > 0 else 0.0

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

        feat.index.name = 'phone_number'
        return feat.fillna(0.0)

    def _col(self, df, candidates):
        """Return the first matching column name from candidates, or None."""
        for c in candidates:
            if df is not None and c in df.columns:
                return c
        return None
