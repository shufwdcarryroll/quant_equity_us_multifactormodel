import numpy as np
import pandas as pd

from common import BENCHMARK, EQUAL_WEIGHT, SECTORS, yu

VALUE_METRICS = {"earnings_yield": 1, "book_to_market": 1, "dividend_yield": 1}
QUALITY_METRICS = {
    "roe": 1,
    "roa": 1,
    "gross_profitability": 1,
    "debt_to_assets": -1,
}
MIN_HISTORY = 12
REVISION_WINDOW = 3
REVISION_LAG = 0

YU_FACTORS = list(yu.FACTORS)
NEW_FACTORS = ["value_hist", "quality_hist", "revisions"]
V2_FACTORS = ["momentum", "low_volatility", "trend", *NEW_FACTORS]
BOFA_FACTORS = ["momentum", "revisions", "value_hist"]
SCORED = [
    *YU_FACTORS,
    "yu_multi_factor",
    *NEW_FACTORS,
    "multi_factor_v2",
    "bofa_style",
]
PORTFOLIOS = [*SCORED, EQUAL_WEIGHT]
STRATEGIES = [*PORTFOLIOS, BENCHMARK]

# Comparisons tested with Yu's bootstrap, Holm-corrected within each family.
COMPARISONS = [
    ("own_history_vs_cross_section", "value_hist", "value"),
    ("own_history_vs_cross_section", "quality_hist", "quality"),
    ("new_vs_equal_weight", "value_hist", EQUAL_WEIGHT),
    ("new_vs_equal_weight", "quality_hist", EQUAL_WEIGHT),
    ("new_vs_equal_weight", "revisions", EQUAL_WEIGHT),
    ("new_vs_equal_weight", "multi_factor_v2", EQUAL_WEIGHT),
    ("new_vs_equal_weight", "bofa_style", EQUAL_WEIGHT),
    ("composite_vs_yu", "multi_factor_v2", "yu_multi_factor"),
    ("composite_vs_yu", "bofa_style", "yu_multi_factor"),
]


def own_history_z(frame, min_periods=MIN_HISTORY, window=None):
    """Z-score each column against its own past, using rows up to and including t."""
    if window:
        stats = frame.rolling(window, min_periods=min_periods)
    else:
        stats = frame.expanding(min_periods=min_periods)
    return (frame - stats.mean()) / stats.std()


def own_history_composite(raw, metrics, index, lag, min_periods, window):
    """Own history composite.
    
    Args:
        raw: Description of the raw argument.
        metrics: Description of the metrics argument.
        index: Description of the index argument.
        lag: Description of the lag argument.
        min_periods: Description of the min_periods argument.
        window: Description of the window argument.
    
    Returns:
        None.
    """
    parts = [
        sign * own_history_z(raw[name].shift(lag), min_periods, window)
        for name, sign in metrics.items()
    ]
    combined = sum(parts) / len(parts)
    return yu.zscore(combined.reindex(index))


def revision_breadth(raw):
    """Revision breadth.
    
    Args:
        raw: Description of the raw argument.
    
    Returns:
        None.
    """
    up, down = raw["revisions_up"], raw["revisions_down"]
    return (up - down) / (up + down)


def revision_score(raw, index, window=REVISION_WINDOW, lag=REVISION_LAG):
    """Revision score.
    
    Args:
        raw: Description of the raw argument.
        index: Description of the index argument.
        window: Description of the window argument.
        lag: Description of the lag argument.
    
    Returns:
        None.
    """
    smooth = revision_breadth(raw).rolling(window, min_periods=window).mean()
    return yu.zscore(smooth.shift(lag).reindex(index))


def build_scores(
    returns,
    daily,
    ratios,
    raw,
    fundamental_lag=yu.FUNDAMENTAL_LAG,
    min_history=MIN_HISTORY,
    window=None,
    revision_window=REVISION_WINDOW,
    revision_lag=REVISION_LAG,
):
    """Build scores.
    
    Args:
        returns: Description of the returns argument.
        daily: Description of the daily argument.
        ratios: Description of the ratios argument.
        raw: Description of the raw argument.
        fundamental_lag: Description of the fundamental_lag argument.
        min_history: Description of the min_history argument.
        window: Description of the window argument.
        revision_window: Description of the revision_window argument.
        revision_lag: Description of the revision_lag argument.
    
    Returns:
        None.
    """
    base = yu.build_factor_scores(returns, daily, ratios, fundamental_lag)
    index = returns.index
    new = {
        "value_hist": own_history_composite(
            raw, VALUE_METRICS, index, fundamental_lag, min_history, window
        ),
        "quality_hist": own_history_composite(
            raw, QUALITY_METRICS, index, fundamental_lag, min_history, window
        ),
        "revisions": revision_score(raw, index, revision_window, revision_lag),
    }
    scores = {name: base[name] for name in YU_FACTORS}
    scores["yu_multi_factor"] = base[yu.MULTI_FACTOR]
    scores.update(new)

    # Keep months where every sector has every factor, as Yu does.
    missing = sum(scores[name].reindex(index).isna().sum(axis=1) for name in scores)
    complete = missing.index[missing == 0]
    scores = {name: table.reindex(complete) for name, table in scores.items()}
    scores["multi_factor_v2"] = yu.average_zscores([scores[f] for f in V2_FACTORS])
    scores["bofa_style"] = yu.average_zscores([scores[f] for f in BOFA_FACTORS])
    return scores


def build_targets(scores, names=SCORED, top_n=yu.TOP_N):
    """Build targets.
    
    Args:
        scores: Description of the scores argument.
        names: Description of the names argument.
        top_n: Description of the top_n argument.
    
    Returns:
        None.
    """
    targets = {name: yu.top_n_weights(scores[name], top_n) for name in names}
    index = scores[names[0]].index
    targets[EQUAL_WEIGHT] = pd.DataFrame(1 / len(SECTORS), index=index, columns=SECTORS)
    return targets


def run(targets, returns, cost_bps=yu.COST_BPS):
    """Run.
    
    Args:
        targets: Description of the targets argument.
        returns: Description of the returns argument.
        cost_bps: Description of the cost_bps argument.
    
    Returns:
        None.
    """
    return yu.run_strategies(targets, returns, returns[BENCHMARK], cost_bps)


def performance_table(net, turnover, targets, risk_free):
    """Performance table.
    
    Args:
        net: Description of the net argument.
        turnover: Description of the turnover argument.
        targets: Description of the targets argument.
        risk_free: Description of the risk_free argument.
    
    Returns:
        None.
    """
    rebalances = turnover.iloc[1:]
    rows = []
    for period, dates in yu.study_periods(net.index).items():
        tail = int(np.ceil(len(dates) * yu.CVAR_LEVEL))
        for strategy in net.columns:
            returns = net.loc[dates, strategy]
            row = {
                "period": period,
                "strategy": strategy,
                "start": dates[0].date(),
                "end": dates[-1].date(),
                "months": len(returns),
                "annual_return": yu.annual_return(returns),
                "volatility": returns.std() * np.sqrt(12),
                "sharpe": yu.sharpe_ratio(returns, risk_free),
                "max_drawdown": yu.max_drawdown(returns),
                "cvar_95": returns.nsmallest(tail).mean(),
                "hit_rate_vs_equal_weight": (
                    returns > net.loc[dates, EQUAL_WEIGHT]
                ).mean(),
            }
            if strategy in targets:
                held = yu.held_weights(targets[strategy], dates).mean()
                row["avg_one_way_turnover"] = rebalances[strategy].reindex(dates).mean()
                row["effective_sectors"] = 1 / (held**2).sum()
            rows.append(row)
    return pd.DataFrame(rows)


def pairwise_tests(net, risk_free, comparisons=COMPARISONS, seed=yu.RANDOM_SEED):
    """Pairwise tests.
    
    Args:
        net: Description of the net argument.
        risk_free: Description of the risk_free argument.
        comparisons: Description of the comparisons argument.
        seed: Description of the seed argument.
    
    Returns:
        None.
    """
    rng = np.random.default_rng(seed)
    names = sorted({n for _, a, b in comparisons for n in (a, b)})
    rows = []
    for period, dates in yu.study_periods(net.index).items():
        sample = net.loc[dates]
        annual = yu.annual_return(sample)
        sharpe = yu.sharpe_ratio(sample, risk_free)
        indices = yu.bootstrap_indices(len(dates), rng)
        rf = risk_free.reindex(dates).to_numpy()
        draws = {
            name: yu.bootstrap_metrics(sample[name].to_numpy(), rf, indices)
            for name in names
        }
        for family, left, right in comparisons:
            rows.append(
                {
                    "period": period,
                    "family": family,
                    "strategy": left,
                    "comparator": right,
                    "annual_return_diff": annual[left] - annual[right],
                    **yu.summarize_draws(
                        "annual_diff", draws[left][0] - draws[right][0]
                    ),
                    "sharpe_diff": sharpe[left] - sharpe[right],
                    **yu.summarize_draws(
                        "sharpe_diff", draws[left][1] - draws[right][1]
                    ),
                }
            )
    tests = pd.DataFrame(rows)
    groups = tests.groupby(["period", "family"])
    for column in ("annual_diff_p", "sharpe_diff_p"):
        tests[f"{column}_holm"] = groups[column].transform(yu.holm_adjust)
    return tests


def value_pick_rates(scores):
    """Share of months each sector is a top-3 pick, by value method."""
    rates = {
        name: yu.top_n_weights(scores[name]).gt(0).mean()
        for name in ("value", "value_hist", "quality", "quality_hist")
    }
    return pd.DataFrame(rates)


def sensitivity_table(returns, daily, ratios, raw, risk_free):
    """Sensitivity table.
    
    Args:
        returns: Description of the returns argument.
        daily: Description of the daily argument.
        ratios: Description of the ratios argument.
        raw: Description of the raw argument.
        risk_free: Description of the risk_free argument.
    
    Returns:
        None.
    """
    focus = ["value_hist", "quality_hist", "revisions", "multi_factor_v2", "bofa_style"]
    scenarios = [
        ("baseline", {}, {}),
        ("min_history_24m", {"min_history": 24}, {}),
        ("rolling_36m_window", {"window": 36}, {}),
        ("revisions_unsmoothed", {"revision_window": 1}, {}),
        ("revisions_lag_1m", {"revision_lag": 1}, {}),
        ("fundamental_lag_2m", {"fundamental_lag": 2}, {}),
        ("top_2", {}, {"top_n": 2}),
        ("top_4", {}, {"top_n": 4}),
        ("cost_25bps", {}, {"cost_bps": 25.0}),
    ]
    rows = []
    for name, score_options, run_options in scenarios:
        scores = build_scores(returns, daily, ratios, raw, **score_options)
        top_n = run_options.get("top_n", yu.TOP_N)
        cost = run_options.get("cost_bps", yu.COST_BPS)
        targets = build_targets(scores, focus, top_n)
        net, _, _ = run(targets, returns, cost)
        annual = yu.annual_return(net)
        sharpe = yu.sharpe_ratio(net, risk_free)
        for strategy in focus:
            rows.append(
                {
                    "scenario": name,
                    "strategy": strategy,
                    "start": net.index[0].date(),
                    "months": len(net),
                    "annual_return": annual[strategy],
                    "sharpe": sharpe[strategy],
                    "excess_vs_equal_weight": annual[strategy] - annual[EQUAL_WEIGHT],
                }
            )
    return pd.DataFrame(rows)
