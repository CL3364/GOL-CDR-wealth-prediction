"""
Featurizer submission 5: Spectral Graph Embeddings + Mobile Money features.

Architecture:
  1. Spectral embeddings (k=16 Laplacian eigenvectors) — captures social community structure
  2. Mobile money convolution features (from submission_2 logic)

Key design decisions:
  - Pure scipy/numpy — NO PyTorch dependency → runs safely on eval server
  - Spectral k=16: tuned on synthetic data (ΔR² = +0.00086, only positive graph feature)
  - MM features: log1p + has_mobile_money flag for the 67% non-MM majority
  - Spectral captures 2-hop+ neighborhood information CIDER misses
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as sla


class Featurizer:
    def name(self) -> str:
        return "spectral_mm_v5"

    def featurize(self, cdr, mobile_money, mobile_data, recharges, antennas, shapefiles) -> pd.DataFrame:
        results = []

        # ── A. Spectral graph embeddings ─────────────────────────────────────────
        spec_df = self._spectral_features(cdr, k=16)
        results.append(spec_df)

        # ── B. Mobile money features ─────────────────────────────────────────────
        mm_df = self._mobile_money_features(cdr, mobile_money)
        results.append(mm_df)

        # ── Merge all on phone_number ─────────────────────────────────────────────
        # Start from the full CDR phone index so we don't drop anyone
        all_phones = self._all_cdr_phones(cdr)
        out = pd.DataFrame(index=all_phones)
        out.index.name = "phone_number"
        for df in results:
            out = out.join(df, how="left")
        out = out.fillna(0.0)
        return out

    # ─────────────────────────────────────────────────────────────────────────────
    # Spectral graph embeddings
    # ─────────────────────────────────────────────────────────────────────────────
    def _spectral_features(self, cdr, k=16):
        """
        Compute the k smallest non-trivial eigenvectors of the normalized graph Laplacian.

        Why this works:
          - L = I - D^{-1/2} A D^{-1/2}
          - Eigenvectors partition the graph into communities at increasingly fine resolutions
          - Nodes in the same community (e.g., household cluster) get similar embedding values
          - On real data, community = household/neighborhood → correlated with wealth

        Complexity: O(N * k) via ARPACK sparse eigensolver (fast even for N~10k)
        """
        if cdr is None:
            return pd.DataFrame()

        caller_col    = self._col(cdr, ["caller_msisdn", "caller_id", "phone_number"])
        recipient_col = self._col(cdr, ["recipient_msisdn", "recipient_id", "callee_msisdn"])
        if caller_col is None or recipient_col is None:
            return pd.DataFrame()

        phones = pd.Index(pd.concat([cdr[caller_col], cdr[recipient_col]]).dropna().unique())
        p2i = {p: i for i, p in enumerate(phones)}
        N   = len(phones)
        if N < k + 2:
            return pd.DataFrame()

        # Build undirected binary adjacency
        valid = cdr[[caller_col, recipient_col]].dropna().drop_duplicates()
        si = np.array([p2i[p] for p in valid[caller_col] if p in p2i])
        di = np.array([p2i[p] for p in valid[recipient_col] if p in p2i])
        sa = np.concatenate([si, di])
        da = np.concatenate([di, si])
        A  = sp.coo_matrix((np.ones(len(sa)), (sa, da)), shape=(N, N)).tocsr()
        A.data = np.ones_like(A.data)   # binarize

        if A.nnz == 0:
            return pd.DataFrame()

        # Normalized Laplacian
        deg = np.maximum(np.array(A.sum(axis=1)).flatten(), 1)
        Ds  = sp.diags(deg ** -0.5)
        L   = sp.eye(N) - Ds @ A @ Ds

        # Smallest k+1 eigenvectors; skip trivial zero-eigenvalue vector
        try:
            ev, ec = sla.eigsh(L, k=k + 1, which="SM", tol=1e-5, maxiter=5000)
        except Exception:
            return pd.DataFrame()

        sort_idx = np.argsort(ev)
        ec = ec[:, sort_idx][:, 1:]   # drop trivial, keep k eigenvectors

        cols = [f"spec_emb_{i}" for i in range(k)]
        df   = pd.DataFrame(ec, index=phones, columns=cols)
        df.index.name = "phone_number"
        df["spec_in_graph"] = 1.0
        return df

    # ─────────────────────────────────────────────────────────────────────────────
    # Mobile money features
    # ─────────────────────────────────────────────────────────────────────────────
    def _mobile_money_features(self, cdr, mobile_money):
        """
        Direct mobile money statistics (log-transformed).
        Includes received amounts so agents/net-receivers are captured.
        """
        if mobile_money is None or len(mobile_money) == 0:
            return pd.DataFrame()

        # Detect column names
        sender_col  = self._col(mobile_money, ["caller_id", "sender_id", "phone_number"])
        recv_col    = self._col(mobile_money, ["recipient_id", "receiver_id", "callee_id"])
        amount_col  = self._col(mobile_money, ["amount"])
        if sender_col is None or amount_col is None:
            return pd.DataFrame()

        mm = mobile_money.copy()
        mm["_amount"] = pd.to_numeric(mm[amount_col], errors="coerce").fillna(0)

        # Sent amounts (sender perspective)
        sent = mm.groupby(sender_col)["_amount"].agg(
            n_txn="count",
            total_sent="sum",
            avg_amount="mean",
        ).rename_axis("phone_number")

        # Received amounts (recipient perspective)
        if recv_col is not None:
            recv = mm.groupby(recv_col)["_amount"].agg(
                total_recv="sum",
            ).rename_axis("phone_number")
            sent = sent.join(recv, how="outer").fillna(0)
        else:
            sent["total_recv"] = 0.0

        # Unique transaction days
        ts_col = self._col(mm, ["timestamp", "datetime", "date"])
        if ts_col is not None:
            try:
                mm["_date"] = pd.to_datetime(mm[ts_col]).dt.date
                n_days = mm.groupby(sender_col)["_date"].nunique().rename_axis("phone_number")
                sent = sent.join(n_days.rename("n_txn_days"), how="left").fillna(0)
            except Exception:
                sent["n_txn_days"] = 0
        else:
            sent["n_txn_days"] = 0

        out = pd.DataFrame(index=sent.index)
        out["mm_log_total"]    = np.log1p(sent["total_sent"])
        out["mm_log_recv"]     = np.log1p(sent.get("total_recv", 0))
        out["mm_log_n_txn"]    = np.log1p(sent["n_txn"])
        out["mm_log_avg"]      = np.log1p(sent["avg_amount"])
        out["mm_log_n_days"]   = np.log1p(sent["n_txn_days"])
        out["has_mobile_money"] = 1.0
        out.index.name = "phone_number"
        return out

    # ─────────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────────
    def _all_cdr_phones(self, cdr):
        """Union of all caller + recipient phone numbers."""
        if cdr is None:
            return pd.Index([])
        caller_col    = self._col(cdr, ["caller_msisdn", "caller_id", "phone_number"])
        recipient_col = self._col(cdr, ["recipient_msisdn", "recipient_id", "callee_msisdn"])
        parts = []
        if caller_col:    parts.append(cdr[caller_col].dropna())
        if recipient_col: parts.append(cdr[recipient_col].dropna())
        if not parts:
            return pd.Index([])
        return pd.Index(pd.concat(parts).unique())

    def _col(self, df, candidates):
        """Return the first column name from candidates that exists in df."""
        if df is None:
            return None
        for c in candidates:
            if c in df.columns:
                return c
        return None
