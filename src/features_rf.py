# src/features_rf.py -- leak-free, order-safe features shared by every model.
#
# Behaviour features use only transactions from STRICTLY EARLIER MINUTES. The raw data has
# ~5M rows but timestamps only to the minute, so almost every row shares its minute with
# others (up to ~11,000 in one minute). The order of rows inside a minute is an artifact of
# how the file was written and carries label signal (it inflated validation PR-AUC from
# ~0.21 to ~0.45). Counting only earlier minutes makes every feature independent of that
# order, so the pandas pipeline and the Spark export give identical features.
# The `day` column is NOT a feature.
import numpy as np
import pandas as pd

PAY_FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]
LABEL = "is_laundering"


def _earlier_minutes(key, secs, paid):
    """Per row: count / amount sum of the account's transactions in strictly earlier
    minutes, and seconds since its last transaction in an earlier minute (-1 if none)."""
    t = pd.DataFrame({"k": key, "s": secs.values, "p": paid.values})
    u = t.groupby(["k", "s"], sort=True).agg(n=("p", "size"), amt=("p", "sum")).reset_index()
    u["prev_n"] = u.groupby("k")["n"].cumsum() - u["n"]
    u["prev_amt"] = u.groupby("k")["amt"].cumsum() - u["amt"]
    u["gap"] = u["s"] - u.groupby("k")["s"].shift(1)
    m = t[["k", "s"]].merge(u[["k", "s", "prev_n", "prev_amt", "gap"]], on=["k", "s"], how="left")
    return m["prev_n"].values, m["prev_amt"].values, m["gap"].fillna(-1).values


def build_features(df):
    """df: cleaned frame from src.data.clean() (or the Spark export with the same column
    names). Returns a feature frame with the same index, plus the label."""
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

    # ---- behaviour features: strictly earlier minutes only ----
    f_n, f_amt, f_gap = _earlier_minutes(from_key, secs, paid)
    t_n, _, t_gap = _earlier_minutes(to_key, secs, paid)
    out["from_prev_count"] = f_n.astype("int32")
    out["from_secs_since_last"] = f_gap
    out["to_prev_count"] = t_n.astype("int32")
    out["to_secs_since_last"] = t_gap
    out["from_prev_amt_sum"] = f_amt
    prev_mean = f_amt / np.where(f_n > 0, f_n, np.nan)
    out["amt_vs_from_avg"] = pd.Series(paid.values / prev_mean, index=df.index).fillna(-1)

    out[LABEL] = df[LABEL]
    return out


def feature_columns(feats):
    return [c for c in feats.columns if c != LABEL]


def assert_order_invariant(df, feats, seed=0):
    """Shuffle the rows inside each minute and rebuild: every feature must be unchanged.
    Guards against the within-minute row-order artifact. df keeps its index labels."""
    rng = np.random.default_rng(seed)
    shuffled = df.assign(_r=rng.random(len(df))).sort_values(["timestamp", "_r"]).drop(columns="_r")
    again = build_features(shuffled).loc[feats.index]
    bad = [c for c in feats.columns if not np.allclose(again[c].values, feats[c].values, equal_nan=True)]
    assert not bad, f"features depend on row order inside a minute: {bad}"
