import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from common import HOLDOUT_START, SECTORS, yu

ML_FEATURES = ["momentum", "low_volatility", "trend", "value_hist", "quality_hist", "revisions"]
MIN_TRAIN_MONTHS = 24
RIDGE_ALPHA = 10.0


def make_models():
    """Make models.    
    Returns:        None.    """
    return {
        "ridge": lambda: Ridge(alpha=RIDGE_ALPHA),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=300,
            max_depth=3,
            min_samples_leaf=20,
            max_features=0.5,
            random_state=yu.RANDOM_SEED,
            n_jobs=-1,
        ),
    }


def relative_forward_returns(returns):
    """Return in month t+1 minus the cross-sector average, stored at month t."""
    forward = returns[SECTORS].shift(-1)
    return forward.sub(forward.mean(axis=1), axis=0)


def build_panel(scores, returns):
    """Build panel.
    
    Args:
        scores: Description of the scores argument.
        returns: Description of the returns argument.
    
    Returns:
        None.
    """
    features = pd.concat(
        {name: scores[name].stack() for name in ML_FEATURES}, axis=1
    ).rename_axis(["date", "ticker"])
    target = relative_forward_returns(returns).stack().rename("target")
    target = target.rename_axis(["date", "ticker"]).reindex(features.index)
    return features, target


def walk_forward(features, target, factory, start=HOLDOUT_START, min_train=MIN_TRAIN_MONTHS):
    """Predictions indexed by decision month; also returns per-fit model details."""
    dates = features.index.get_level_values("date").unique().sort_values()
    predictions, details = {}, []
    for decision in dates[dates >= start]:
        # The target at t needs the return at t+1, so only t < decision is known.
        train_dates = dates[dates < decision]
        if len(train_dates) < min_train:
            continue
        train_x = features.loc[train_dates]
        train_y = target.loc[train_dates]
        keep = train_y.notna()
        model = factory()
        model.fit(train_x[keep].to_numpy(), train_y[keep].to_numpy())
        today = features.loc[decision]
        predictions[decision] = pd.Series(model.predict(today.to_numpy()), index=today.index)
        if hasattr(model, "coef_"):
            weights = model.coef_
        else:
            weights = model.feature_importances_
        details.append({"date": decision, "train_rows": int(keep.sum()), **dict(zip(ML_FEATURES, weights))})
    table = pd.DataFrame(predictions).T.reindex(columns=SECTORS)
    return table, pd.DataFrame(details)


def information_coefficients(signals, returns):
    """Monthly Spearman correlation between a signal and next-month relative returns."""
    realized = relative_forward_returns(returns)
    rows = {}
    for name, signal in signals.items():
        values = {}
        for date, row in signal.iterrows():
            outcome = realized.loc[date] if date in realized.index else None
            if outcome is None or outcome.isna().all():
                continue
            pair = pd.concat([row, outcome], axis=1).dropna()
            values[date] = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1]).statistic
        rows[name] = pd.Series(values)
    return pd.DataFrame(rows)


def ic_summary(ic):
    """Ic summary.
    
    Args:
        ic: Description of the ic argument.
    
    Returns:
        None.
    """
    n = ic.notna().sum()
    mean = ic.mean()
    return pd.DataFrame(
        {
            "months": n,
            "mean_ic": mean,
            "ic_std": ic.std(),
            "t_stat": mean / ic.std() * np.sqrt(n),
            "share_positive": (ic > 0).mean(),
        }
    )


def run_ml(scores, returns):
    """Run ml.
    
    Args:
        scores: Description of the scores argument.
        returns: Description of the returns argument.
    
    Returns:
        None.
    """
    features, target = build_panel(scores, returns)
    predictions, details = {}, {}
    for name, factory in make_models().items():
        predictions[name], details[name] = walk_forward(features, target, factory)
    return predictions, details
