import numpy as np
import pandas as pd
import pytest

from extension_analysis import (
    ML_STRATEGIES,
    build_strategies,
    evaluate_strategies,
    ml_models,
)
from model import HOLDOUT_START, MODEL_DIR, MULTI_FACTOR, RESULTS_DIR

MODEL_1_RESULTS = MODEL_DIR.parent / "Model_1" / "results"
DECISION = pd.Timestamp("2023-06-30")


@pytest.fixture(scope="module")
def built():
    """Built.    
    Returns:        None.    """
    return build_strategies()


def read_returns(path):
    """Read returns.
    
    Args:
        path: Description of the path argument.
    
    Returns:
        None.
    """
    return pd.read_csv(path, index_col="date", parse_dates=True)


def assert_same_returns(strategies, committed):
    """Assert same returns.
    
    Args:
        strategies: Description of the strategies argument.
        committed: Description of the committed argument.
    
    Returns:
        None if the assertion passes.
    """
    pd.testing.assert_frame_equal(
        strategies[committed.columns],
        committed,
        check_freq=False,
        check_names=False,
        rtol=0,
        atol=1e-12,
    )


def test_matches_original_model(built):
    """Test matches original model.
    
    Args:
        built: Description of the built argument.
    
    Returns:
        None if the assertion passes.
    """
    committed = read_returns(RESULTS_DIR / "strategy_net_returns_monthly.csv")
    strategies = built[4].rename(columns={"yu_multi_factor": MULTI_FACTOR})
    assert_same_returns(strategies, committed)


def test_matches_model_1(built):
    """Test matches model 1.
    
    Args:
        built: Description of the built argument.
    
    Returns:
        None if the assertion passes.
    """
    committed = read_returns(MODEL_1_RESULTS / "strategy_net_returns_monthly.csv")
    assert_same_returns(built[4], committed)


def test_ml_covers_holdout(built):
    """Test ml covers holdout.
    
    Args:
        built: Description of the built argument.
    
    Returns:
        None if the assertion passes.
    """
    ml = built[4][ML_STRATEGIES]
    holdout = ml.index >= HOLDOUT_START
    assert holdout.sum() == 48
    assert ml[holdout].notna().all().all()
    assert ml[~holdout].isna().all().all()


def test_walk_forward_ignores_later_targets(built):
    """Test walk forward ignores later targets.
    
    Args:
        built: Description of the built argument.
    
    Returns:
        None if the assertion passes.
    """
    returns, _, signals = built[:3]
    features, target = ml_models.build_panel(signals, returns)
    ridge = ml_models.make_models()["ridge"]
    later = target.index.get_level_values("date") >= DECISION
    changed = target.mask(later, -target)
    base = ml_models.walk_forward(features, target, ridge, start=DECISION)[0]
    other = ml_models.walk_forward(features, changed, ridge, start=DECISION)[0]
    pd.testing.assert_series_equal(base.loc[DECISION], other.loc[DECISION])
    assert not np.allclose(base.iloc[-1], other.iloc[-1])


def test_bootstrap_matches_original_model(built):
    """Test bootstrap matches original model.
    
    Args:
        built: Description of the built argument.
    
    Returns:
        None if the assertion passes.
    """
    _, risk_free, _, _, strategies, rebalances = built
    tests = evaluate_strategies(strategies, rebalances, risk_free)[1]
    original = pd.read_csv(RESULTS_DIR / "pairwise_tests.csv")
    original = original.replace({MULTI_FACTOR: "yu_multi_factor"})
    keys = ["period", "strategy", "comparator"]
    merged = tests.merge(original, on=keys, suffixes=("", "_original"))
    assert len(merged) == 21
    for column in ("annual_diff_p", "sharpe_diff_p"):
        assert np.array_equal(merged[column], merged[f"{column}_original"])
