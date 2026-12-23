import importlib
import sys

import numpy as np
import pandas as pd

from model import (
    BENCHMARK,
    EQUAL_WEIGHT,
    HOLDOUT_START,
    MODEL_DIR,
    RANDOM_SEED,
    SECTORS,
    annual_return,
    bootstrap_indices,
    bootstrap_metrics,
    held_weights,
    holm_adjust,
    max_drawdown,
    run_strategies,
    sharpe_ratio,
    study_periods,
    summarize_draws,
    top_n_weights,
)

sys.dont_write_bytecode = True
sys.path.append(str(MODEL_DIR.parent / "Model_1"))
common = importlib.import_module("common")
value_history = importlib.import_module("value_history")
ml_models = importlib.import_module("ml_models")
attribution = importlib.import_module("attribution")

LABELS = {
    "momentum": "Momentum",
    "low_volatility": "Low Volatility",
    "trend": "Trend",
    "value": "Value, cross-section",
    "quality": "Quality, cross-section",
    "yu_multi_factor": "Multi-Factor",
    "value_hist": "Value, own history",
    "quality_hist": "Quality, own history",
    "revisions": "Earnings Revisions",
    "multi_factor_v2": "Multi-Factor v2",
    "bofa_style": "Mom + Rev + Value",
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    EQUAL_WEIGHT: "Equal Weight",
    BENCHMARK: "SPY",
}
ML_STRATEGIES = ["ridge", "random_forest"]
SIGNALS = [name for name in LABELS if name not in (EQUAL_WEIGHT, BENCHMARK)]
SCORED = [name for name in SIGNALS if name not in ML_STRATEGIES]
COMBINED = ["yu_multi_factor", "multi_factor_v2", "bofa_style", *ML_STRATEGIES]
SINGLE = ["momentum", "revisions"]
COMPARISONS = [
    *[("vs_equal_weight", name, EQUAL_WEIGHT) for name in SIGNALS],
    *[("combined_vs_single", left, right) for left in COMBINED for right in SINGLE],
    ("value_method", "value_hist", "value"),
    ("revisions_vs_momentum", "revisions", "momentum"),
]
P_VALUES = [
    "annual_diff_p",
    "annual_diff_p_holm",
    "sharpe_diff_p",
    "sharpe_diff_p_holm",
]
SECTOR_STRATEGIES = ["momentum", "yu_multi_factor", "value", "value_hist"]


def build_strategies():
    """Build strategies.    
    Returns:        None.    """
    returns, daily, ratios, risk_free = common.load_inputs()
    scores = value_history.build_scores(
        returns, daily, ratios, common.load_raw_panel()
    )
    targets = value_history.build_targets(scores)
    net, _, turnover = value_history.run(targets, returns)

    features, target = ml_models.build_panel(scores, returns)
    factories = ml_models.make_models()
    first_decision = HOLDOUT_START - pd.offsets.MonthEnd(1)
    predictions = {
        name: ml_models.walk_forward(features, target, factory, start=first_decision)[0]
        for name, factory in factories.items()
    }
    ml_targets = {name: top_n_weights(table) for name, table in predictions.items()}
    ml_net, _, ml_turnover = run_strategies(ml_targets, returns, returns[BENCHMARK])

    strategies = pd.concat([net, ml_net[ML_STRATEGIES]], axis=1)[list(LABELS)]
    signals = {**scores, **predictions}
    targets = {**targets, **ml_targets}

    turnover = pd.concat([turnover, ml_turnover], axis=1)
    rebalances = turnover.mask(turnover.notna().cumsum() == 1)
    return returns, risk_free, signals, targets, strategies, rebalances


def evaluate_strategies(strategies, rebalances, risk_free):
    """Evaluate strategies.
    
    Args:
        strategies: Description of the strategies argument.
        rebalances: Description of the rebalances argument.
        risk_free: Description of the risk_free argument.
    
    Returns:
        None.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    performance, tests = [], []
    for period, dates in study_periods(strategies.index).items():
        sample = strategies.loc[dates].dropna(axis=1)
        annual = annual_return(sample)
        sharpe = sharpe_ratio(sample, risk_free)
        performance.append(
            pd.DataFrame(
                {
                    "period": period,
                    "months": len(dates),
                    "annual_return": annual,
                    "volatility": sample.std() * np.sqrt(12),
                    "sharpe": sharpe,
                    "max_drawdown": sample.apply(max_drawdown),
                    "avg_one_way_turnover": rebalances.loc[dates].mean(),
                    "excess_vs_equal_weight": annual - annual[EQUAL_WEIGHT],
                },
                index=sample.columns,
            )
        )

        indices = bootstrap_indices(len(dates), rng)
        rf = risk_free.reindex(dates).to_numpy()
        draws = {
            name: bootstrap_metrics(sample[name].to_numpy(), rf, indices)
            for name in sample
        }
        tests += [
            {
                "period": period,
                "family": family,
                "strategy": left,
                "comparator": right,
                "annual_return_diff": annual[left] - annual[right],
                **summarize_draws("annual_diff", draws[left][0] - draws[right][0]),
                "sharpe_diff": sharpe[left] - sharpe[right],
                **summarize_draws("sharpe_diff", draws[left][1] - draws[right][1]),
            }
            for family, left, right in COMPARISONS
            if left in sample
        ]

    tests = pd.DataFrame(tests)
    groups = tests.groupby(["period", "family"])
    for column in ("annual_diff_p", "sharpe_diff_p"):
        tests[f"{column}_holm"] = groups[column].transform(holm_adjust)
    versus_equal = tests[tests["family"] == "vs_equal_weight"]
    p_values = versus_equal.set_index(["period", "strategy"])[P_VALUES]
    performance = (
        pd.concat(performance)
        .rename_axis("strategy")
        .reset_index()
        .join(p_values, on=["period", "strategy"])
    )
    return performance, tests


def factor_attribution(strategies):
    """Factor attribution.
    
    Args:
        strategies: Description of the strategies argument.
    
    Returns:
        None.
    """
    factors = attribution.load_french()
    periods = study_periods(strategies.index)
    active = strategies[SIGNALS].sub(strategies[EQUAL_WEIGHT], axis=0)
    tables = []
    for period in ("full", "holdout"):
        dates = periods[period]
        sample = strategies.loc[dates].dropna(axis=1)
        table = attribution.attribution_table(sample, factors, list(sample))
        spanning = attribution.regress(
            active.loc[dates, "revisions"], active, ["momentum"]
        )
        spanning.update(
            strategy="revisions", target="active_vs_equal_weight", model="momentum"
        )
        rows = pd.concat([table, pd.DataFrame([spanning])])
        tables.append(rows.assign(period=period))
    return pd.concat(tables, ignore_index=True)


def fama_macbeth(signals, relative, names, decisions):
    """Fama macbeth.
    
    Args:
        signals: Description of the signals argument.
        relative: Description of the relative argument.
        names: Description of the names argument.
        decisions: Description of the decisions argument.
    
    Returns:
        None.
    """
    slopes = []
    for date in decisions:
        design = [np.ones(len(SECTORS)), *[signals[name].loc[date] for name in names]]
        fit = np.linalg.lstsq(np.column_stack(design), relative.loc[date], rcond=None)
        slopes.append(fit[0][1:])
    return pd.DataFrame(slopes, index=decisions, columns=names)


def signal_tests(signals, returns):
    """Signal tests.
    
    Args:
        signals: Description of the signals argument.
        returns: Description of the returns argument.
    
    Returns:
        None.
    """
    ic = ml_models.information_coefficients(signals, returns)
    ic.index = ic.index + pd.offsets.MonthEnd(1)
    relative = ml_models.relative_forward_returns(returns)
    rows = []
    for period, months in study_periods(ic.index).items():
        summary = ml_models.ic_summary(ic.loc[months].dropna(axis=1))
        rows += [
            {
                "period": period,
                "test": "rank_ic",
                "signal": name,
                "months": row["months"],
                "estimate": row["mean_ic"],
                "std_error": row["ic_std"] / np.sqrt(row["months"]),
                "t_stat": row["t_stat"],
            }
            for name, row in summary.iterrows()
        ]

        decisions = months - pd.offsets.MonthEnd(1)
        for test, names in [
            ("fama_macbeth_alone", ["momentum"]),
            ("fama_macbeth_alone", ["revisions"]),
            ("fama_macbeth_joint", ["momentum", "revisions"]),
        ]:
            slopes = fama_macbeth(signals, relative, names, decisions)
            std_errors = slopes.std() / np.sqrt(len(slopes))
            rows += [
                {
                    "period": period,
                    "test": test,
                    "signal": name,
                    "months": len(slopes),
                    "estimate": slopes[name].mean(),
                    "std_error": std_errors[name],
                    "t_stat": slopes[name].mean() / std_errors[name],
                }
                for name in names
            ]
    return pd.DataFrame(rows)


def signal_correlations(signals):
    """Signal correlations.
    
    Args:
        signals: Description of the signals argument.
    
    Returns:
        None.
    """
    panel = pd.concat({name: signals[name].stack() for name in SCORED}, axis=1)
    monthly = panel.groupby(level=0).corr(method="spearman")
    return monthly.groupby(level=1).mean().loc[SCORED, SCORED]


def sector_contributions(targets, returns, months, names=SECTOR_STRATEGIES):
    """Sector contributions.
    
    Args:
        targets: Description of the targets argument.
        returns: Description of the returns argument.
        months: Description of the months argument.
        names: Description of the names argument.
    
    Returns:
        None.
    """
    periods = study_periods(months)
    periods.update({str(year): months[months.year == year] for year in months.year})
    rows = []
    for period, dates in periods.items():
        for name in names:
            held = held_weights(targets[name], dates)
            active = (held - 1 / len(SECTORS)) * returns.loc[dates, SECTORS]
            rows.append(
                pd.DataFrame(
                    {
                        "period": period,
                        "strategy": name,
                        "held_share": (held > 0).mean(),
                        "avg_weight": held.mean(),
                        "active_contribution": active.mean() * 12,
                    }
                )
            )
    return pd.concat(rows).rename_axis("sector").reset_index()
