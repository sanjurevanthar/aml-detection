# src/features_rf.py -- leak-free features for the random forest.
# Behaviour features use PAST transactions only (cumulative counts / shifted values),
# so a row never sees its own label or any future row. The `day` column is NOT a feature.
import numpy as np
import pandas as pd

PAY_FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]
LABEL = "is_laundering"


def build_features(df):
    """df: cleaned (sorted by time) frame from src.data.clean(). Returns a feature frame
    with the same index, plus the label."""
    paid = df["amt_paid"]
    # One shared factorize so a sender code and a receiver code mean the same account.
    src = df["src_bank"].astype(str) + "_" + df["src_acct"].astype(str)
    dst = df["dst_bank"].astype(str) + "_" + df["dst_acct"].astype(str)
    codes = pd.concat([src, dst], ignore_index=True).factorize()[0]
    from_key, to_key = codes[: len(df)], codes[len(df):]
    secs = (df["timestamp"] - df["timestamp"].min()).dt.total_seconds()

    out = pd.DataFrame(index=df.index)
    # ---- row-level features ----
    out["log_amount_paid"] = np.log1p(paid)
    out["amount_ratio"] = (df["amt_received"] / paid.where(paid > 0)).fillna(-1)
    out["is_round_100"] = ((paid % 100) == 0).astype("int8")
    out["ccy_mismatch"] = (df["pay_ccy"] != df["recv_ccy"]).astype("int8")
    out["is_self_transfer"] = (from_key == to_key).astype("int8")
    out["cross_bank"] = (df["src_bank"] != df["dst_bank"]).astype("int8")
    out["hour"] = df["timestamp"].dt.hour.astype("int8")
    for f in PAY_FORMATS:
        out["fmt_" + f.replace(" ", "_")] = (df["pay_format"] == f).astype("int8")

    # ---- past-only behaviour features ----
    for side, key in (("from", from_key), ("to", to_key)):
        k = pd.Series(key, index=df.index)
        out[f"{side}_prev_count"] = k.groupby(k).cumcount().astype("int32")
        gap = secs - secs.groupby(k).shift(1)
        out[f"{side}_secs_since_last"] = gap.fillna(-1)
    k = pd.Series(from_key, index=df.index)
    prev_sum = paid.groupby(k).cumsum() - paid
    prev_mean = prev_sum / out["from_prev_count"].replace(0, np.nan)
    out["from_prev_amt_sum"] = prev_sum
    out["amt_vs_from_avg"] = (paid / prev_mean).fillna(-1)

    out[LABEL] = df[LABEL]
    return out


def feature_columns(feats):
    return [c for c in feats.columns if c != LABEL]
