import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

import attribution
import ml_models
import value_history as va
from common import SECTORS, load_inputs, load_raw_panel, yu

CUTOFF = pd.Timestamp("2023-06-30")


@pytest.fixture(scope="module")
def inputs():
    """Inputs.    
    Returns:        None.    """
    returns, daily, ratios, risk_free = load_inputs()
    return returns, daily, ratios, risk_free, load_raw_panel()


@pytest.fixture(scope="module")
def scores(inputs):
    """Scores.
    
    Args:
        inputs: Description of the inputs argument.
    
    Returns:
        None.
    """
    returns, daily, ratios, _, raw = inputs
    return va.build_scores(returns, daily, ratios, raw)


def scramble_after(table, cutoff):
    """Reverse each row's values after the cutoff so later data is clearly different."""
    changed = table.copy()
    rows = changed.index > cutoff
    changed.loc[rows] = changed.loc[rows].to_numpy()[:, ::-1]
    return changed


def test_own_history_z_ignores_the_future():
    """Test own history z ignores the future.    
    Returns:        None if the assertion passes.    """
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(40, 3)),
                         index=pd.date_range("2018-01-31", periods=40, freq="ME"))
    base = va.own_history_z(frame)
    later = frame.copy()
    later.iloc[26:] = later.iloc[26:] * 5 + 10
    pd.testing.assert_frame_equal(base.iloc[:26], va.own_history_z(later).iloc[:26])


def test_scores_do_not_use_future_data(inputs, scores):
    """Test scores do not use future data.
    
    Args:
        inputs: Description of the inputs argument.
        scores: Description of the scores argument.
    
    Returns:
        None if the assertion passes.
    """
    returns, daily, ratios, _, raw = inputs
    changed = va.build_scores(
        scramble_after(returns, CUTOFF),
        scramble_after(daily, CUTOFF),
        {name: scramble_after(table, CUTOFF) for name, table in ratios.items()},
        {name: scramble_after(table, CUTOFF) for name, table in raw.items()},
    )
    for name, table in scores.items():
        pd.testing.assert_frame_equal(table.loc[:CUTOFF], changed[name].loc[:CUTOFF])


def test_fundamentals_use_prior_month_only(inputs, scores):
    """Test fundamentals use prior month only.
    
    Args:
        inputs: Description of the inputs argument.
        scores: Description of the scores argument.
    
    Returns:
        None if the assertion passes.
    """
    returns, daily, ratios, _, raw = inputs
    bumped = {name: table.copy() for name, table in raw.items()}
    for name in ("earnings_yield", "book_to_market", "dividend_yield", "roe"):
        bumped[name].loc[CUTOFF] = bumped[name].loc[CUTOFF].to_numpy()[::-1]
    changed = va.build_scores(returns, daily, ratios, bumped)
    next_month = CUTOFF + pd.offsets.MonthEnd(1)
    for name in ("value_hist", "quality_hist"):
        pd.testing.assert_series_equal(scores[name].loc[CUTOFF], changed[name].loc[CUTOFF])
        assert not scores[name].loc[next_month].equals(changed[name].loc[next_month])


def test_revision_breadth_definition(inputs):
    """Test revision breadth definition.
    
    Args:
        inputs: Description of the inputs argument.
    
    Returns:
        None if the assertion passes.
    """
    raw = inputs[4]
    up, down = raw["revisions_up"], raw["revisions_down"]
    breadth = va.revision_breadth(raw)
    assert np.allclose(breadth, (up - down) / (up + down), equal_nan=True)
    assert breadth.abs().max().max() <= 1


def test_revisions_use_no_later_month(inputs, scores):
    """Test revisions use no later month.
    
    Args:
        inputs: Description of the inputs argument.
        scores: Description of the scores argument.
    
    Returns:
        None if the assertion passes.
    """
    returns, daily, ratios, _, raw = inputs
    bumped = {name: table.copy() for name, table in raw.items()}
    next_month = CUTOFF + pd.offsets.MonthEnd(1)
    bumped["revisions_up"].loc[next_month] *= 3
    changed = va.build_scores(returns, daily, ratios, bumped)
    pd.testing.assert_series_equal(scores["revisions"].loc[CUTOFF], changed["revisions"].loc[CUTOFF])


def test_portfolios_hold_three_sectors(scores):
    """Test portfolios hold three sectors.
    
    Args:
        scores: Description of the scores argument.
    
    Returns:
        None if the assertion passes.
    """
    targets = va.build_targets(scores)
    for name in va.SCORED:
        weights = targets[name]
        assert (weights.gt(0).sum(axis=1) == yu.TOP_N).all()
        assert np.allclose(weights.sum(axis=1), 1)


def test_new_strategies_share_yus_months(inputs, scores):
    """Test new strategies share yus months.
    
    Args:
        inputs: Description of the inputs argument.
        scores: Description of the scores argument.
    
    Returns:
        None if the assertion passes.
    """
    returns, daily, ratios, _, _ = inputs
    base = yu.build_factor_scores(returns, daily, ratios)
    assert scores["multi_factor_v2"].index.equals(base[yu.MULTI_FACTOR].index)
    pd.testing.assert_frame_equal(scores["yu_multi_factor"], base[yu.MULTI_FACTOR])


def test_ml_predictions_ignore_later_returns(inputs, scores):
    """Test ml predictions ignore later returns.
    
    Args:
        inputs: Description of the inputs argument.
        scores: Description of the scores argument.
    
    Returns:
        None if the assertion passes.
    """
    returns = inputs[0]
    features, target = ml_models.build_panel(scores, returns)
    decision = pd.Timestamp("2023-03-31")
    changed_target = target.copy()
    later = changed_target.index.get_level_values("date") >= decision
    changed_target[later] = changed_target[later] * -5 + 0.3

    def factory():
        """Factory.        
        Returns:            None.        """
        return Ridge(alpha=ml_models.RIDGE_ALPHA)

    dates = features.index.get_level_values("date")
    window = features[dates <= decision]
    base, _ = ml_models.walk_forward(window, target.reindex(window.index), factory, start=decision)
    moved, _ = ml_models.walk_forward(window, changed_target.reindex(window.index), factory, start=decision)
    pd.testing.assert_frame_equal(base, moved)
    assert list(base.index) == [decision]


def test_relative_target_is_next_month():
    """Test relative target is next month.    
    Returns:        None if the assertion passes.    """
    dates = pd.date_range("2022-01-31", periods=3, freq="ME")
    returns = pd.DataFrame(0.0, index=dates, columns=SECTORS)
    returns.loc[dates[1], "XLK"] = 0.11
    target = ml_models.relative_forward_returns(returns)
    assert target.loc[dates[0], "XLK"] == pytest.approx(0.11 - 0.01)
    assert target.loc[dates[1]].abs().max() == pytest.approx(0.0)


def test_french_factors_are_decimal_month_end():
    """Test french factors are decimal month end.    
    Returns:        None if the assertion passes.    """
    factors = attribution.load_french()
    assert set(attribution.FF6 + ["RF"]).issubset(factors.columns)
    assert factors["Mkt-RF"].abs().max() < 0.5
    assert (factors.index == factors.index + pd.offsets.MonthEnd(0)).all()
