# src/split.py -- day-based train / val / test split shared with the rule engine.
#
#   train : days 0-5      val : days 6-7      test : days 8-17
#
# Days 10-17 are a sparse tail (~1,100 rows, ~58% laundering) that looks like a data
# artifact. They stay in test so ML and rules are scored on the same rows, but the
# `is_tail` flag lets us report days 8-9 separately. NEVER use `day` as a model feature.
import pandas as pd

SPLIT_DAYS = {"train": (0, 5), "val": (6, 7), "test": (8, 17)}
TAIL_START_DAY = 10


def assign_split(df):
    """Add `split` and `is_tail` columns. df needs the `day` column from src.data.clean()."""
    df = df.copy()
    df["split"] = pd.NA
    for name, (first, last) in SPLIT_DAYS.items():
        df.loc[df["day"].between(first, last), "split"] = name
    if df["split"].isna().any():
        raise ValueError(f"{int(df['split'].isna().sum())} rows fall outside {SPLIT_DAYS}")
    df["is_tail"] = df["day"] >= TAIL_START_DAY
    return df


def get_splits(df):
    """Return (train, val, test) DataFrames."""
    return tuple(df[df["split"] == s] for s in ("train", "val", "test"))


def test_main_period(test):
    """Test rows from days 8-9 only (no tail), the fair view for reporting."""
    return test[~test["is_tail"]]


def internal_train_folds(train):
    """Return chronological, train-only folds for model selection and early stopping."""
    if "day" not in train:
        raise ValueError("train must contain the day column")

    folds = (
        (train["day"].le(2), train["day"].between(3, 4)),
        (train["day"].le(4), train["day"].eq(5)),
    )
    result = [(train.loc[fit], train.loc[evaluate]) for fit, evaluate in folds]
    if any(fit.empty or evaluate.empty for fit, evaluate in result):
        raise ValueError("train must contain rows in days 0-5 for internal folds")
    return result
