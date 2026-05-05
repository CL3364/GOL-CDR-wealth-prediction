import numpy as np
import pandas as pd


# =============================================================================
# CONVOLUTION PRIMITIVES  (mirrors CDR mm_convolusion.ipynb — Section 4b)
# =============================================================================

def conv1d(signal, kernel):
    """Valid-mode 1D convolution. output[i] = dot(signal[i:i+K], kernel)"""
    N, K = len(signal), len(kernel)
    output = np.zeros(N - K + 1)
    for i in range(N - K + 1):
        output[i] = np.dot(signal[i : i + K], kernel)
    return output


def conv1d_padded(signal, kernel):
    """Same-length convolution via edge-mean padding (output length == input length)."""
    K   = len(kernel)
    pad = K // 2
    if pad == 0:
        return conv1d(signal, kernel)
    left_val  = float(signal[:pad].mean())
    right_val = float(signal[-pad:].mean())
    padded = np.concatenate([[left_val] * pad, signal, [right_val] * pad])
    return conv1d(padded, kernel)[:len(signal)]


def exponential_decay_kernel(size, tau=30.0):
    """Normalized weights decaying as exp(-x/tau); position 0 = highest weight."""
    k = np.exp(-np.arange(size) / tau)
    return k / k.sum()


def gaussian_kernel_1d(size, sigma=1.0):
    """Normalized bell-curve weights centered at the kernel midpoint."""
    x = np.arange(size) - size // 2
    k = np.exp(-x**2 / (2 * sigma**2))
    return k / k.sum()


# =============================================================================
# SIGNAL BUILDER
# =============================================================================

def build_mobile_money_series(mm_df, user_col, time_col, amount_col):
    """
    Sum transaction amounts by day per user, aligned to a shared calendar.
    Returns dict { user_id -> np.array(n_days,) } with zeros for missing days.
    """
    df = mm_df.copy()
    df["_date"] = pd.to_datetime(df[time_col]).dt.normalize()
    all_dates = pd.date_range(df["_date"].min(), df["_date"].max(), freq="D")
    n_days    = len(all_dates)
    date_idx  = {d: i for i, d in enumerate(all_dates)}

    result = {}
    for user, group in df.groupby(user_col):
        series = np.zeros(n_days)
        for date, val in group.groupby("_date")[amount_col].sum().items():
            idx = date_idx.get(date)
            if idx is not None:
                series[idx] = val
        result[user] = series
    return result


# =============================================================================
# FEATURE EXTRACTOR
# =============================================================================

def extract_mobile_money_features(amount_series, tau=30.0, window=30):
    """
    Extracts 3 features per user from their daily transaction series.

    reverse_decay_k = exponential_decay_kernel(window, tau)[::-1]
    Reversing means the last days in each sliding window get the highest weight,
    so the map reflects recent-biased local activity at each time position.

    Example — signal [0, 0, 50, 0, 0, 100, 0] with window=3, tau=30:
      kernel ≈ [0.32, 0.33, 0.35] (reversed: recent end gets 0.35)
      recency_map[4] = 0*0.32 + 0*0.33 + 100*0.35 = 35  (spike at day 5 shows up)

    Features:
      mm_trend      — mean(recency_map[mid:]) - mean(recency_map[:mid])
                      positive = activity grew over the observation window
      mm_burstiness — std(recency_map)
                      high = volatile/spiky activity, low = smooth/steady
      mm_peak_ratio — max / mean of Gaussian-smoothed normalized series
                      high = activity concentrated in isolated big days
                      Example: [0,0,0,1000,0,0,0] -> high ratio
                               [100,100,100,100,100,100,100] -> ratio near 1
    """
    reverse_decay_k = exponential_decay_kernel(window, tau=tau)[::-1]
    gauss_k         = gaussian_kernel_1d(7, sigma=2.0)

    def featurize(raw):
        log_s = np.log1p(raw)
        total = log_s.sum()
        if total == 0:
            return dict(mm_trend=0.0, mm_burstiness=0.0, mm_peak_ratio=0.0)
        recency_map = conv1d_padded(log_s, reverse_decay_k)
        mid         = len(recency_map) // 2
        smooth_map  = conv1d_padded(log_s / total, gauss_k)
        return dict(
            mm_trend      = float(np.mean(recency_map[mid:]) - np.mean(recency_map[:mid])),
            mm_burstiness = float(np.std(recency_map)),
            mm_peak_ratio = float(smooth_map.max() / (smooth_map.mean() + 1e-12)),
        )

    return {user: featurize(raw) for user, raw in amount_series.items()}


# =============================================================================
# FEATURIZER CLASS
# =============================================================================

class Featurizer:

    def name(self):
        return 'mm_convolution'

    def featurize(
        self,
        cdr=None,
        mobile_money=None,
        mobile_data=None,
        recharges=None,
        antennas=None,
        shapefiles=None
    ):
        _cols = ['mm_trend', 'mm_burstiness', 'mm_peak_ratio', 'has_mobile_money']
        if mobile_money is None or len(mobile_money) == 0:
            return pd.DataFrame(columns=_cols)

        # Schema detection — handles column name variation across datasets
        _user_cands = ["caller_id", "phone_number", "msisdn", "subscriber_id",
                       "user_id", "sender_msisdn"]
        _time_cands = ["timestamp", "datetime", "date", "txn_date", "transaction_date"]

        user_col = next((c for c in _user_cands if c in mobile_money.columns), None)
        time_col = next((c for c in _time_cands if c in mobile_money.columns), None)
        if user_col is None or time_col is None:
            raise KeyError(
                f"Could not detect user/time columns. "
                f"Columns found: {list(mobile_money.columns)}"
            )

        mm_series    = build_mobile_money_series(mobile_money, user_col, time_col, "amount")
        mm_feats_raw = extract_mobile_money_features(mm_series)

        if cdr is not None:
            all_users = (set(cdr["caller_msisdn"].unique())
                         | set(cdr["recipient_msisdn"].unique()))
        else:
            all_users = set(mm_series.keys())

        zero_row = dict(mm_trend=0.0, mm_burstiness=0.0, mm_peak_ratio=0.0,
                        has_mobile_money=0.0)
        mm_feats = {}
        for user in all_users:
            if user in mm_feats_raw:
                mm_feats[user] = {**mm_feats_raw[user], "has_mobile_money": 1.0}
            else:
                mm_feats[user] = dict(zero_row)

        result = pd.DataFrame.from_dict(mm_feats, orient="index")
        result.index.name = "phone_number"
        return result
