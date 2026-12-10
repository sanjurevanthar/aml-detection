import pandas as pd
import pytest

from src.split import internal_train_folds


def test_internal_train_folds_are_chronological_and_disjoint():
    train = pd.DataFrame({"day": [0, 1, 2, 3, 4, 5]})

    folds = internal_train_folds(train)

    assert len(folds) == 2
    for fit, evaluate in folds:
        assert fit["day"].max() < evaluate["day"].min()
        assert set(fit.index).isdisjoint(evaluate.index)
        assert set(fit.index).union(evaluate.index).issubset(train.index)


def test_internal_train_folds_reject_missing_days():
    with pytest.raises(ValueError, match="days 0-5"):
        internal_train_folds(pd.DataFrame({"day": [0, 1, 2, 3, 4]}))
