import pandas as pd

import attribution
import figures
import ml_models
import value_history as va
from common import BENCHMARK, EQUAL_WEIGHT, HOLDOUT_START, PLOTS_DIR, RESULTS_DIR, load_inputs, load_raw_panel, yu


def main():
    """Main.    
    Returns:        None.    """
    RESULTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)
    returns, daily, ratios, risk_free = load_inputs()
    raw = load_raw_panel()

    # own-history value/quality, revisions, composites
    scores = va.build_scores(returns, daily, ratios, raw)
    targets = va.build_targets(scores)
    net, gross, turnover = va.run(targets, returns)
    performance = va.performance_table(net, turnover, targets, risk_free)
    tests = va.pairwise_tests(net, risk_free)
    picks = va.value_pick_rates(scores)
    sensitivity = va.sensitivity_table(returns, daily, ratios, raw, risk_free)

    # walk-forward ML on the 2022-2025 holdout
    predictions, details = ml_models.run_ml(scores, returns)
    ml_targets = {name: yu.top_n_weights(table) for name, table in predictions.items()}
    ml_net, _, ml_turnover = yu.run_strategies(ml_targets, returns, returns[BENCHMARK])
    holdout_dates = ml_net.index
    compare = net.loc[holdout_dates, ["multi_factor_v2", "bofa_style", "revisions", EQUAL_WEIGHT, BENCHMARK]]
    holdout_net = pd.concat([ml_net.drop(columns=BENCHMARK), compare], axis=1)
    ml_performance = pd.DataFrame(
        {
            "annual_return": yu.annual_return(holdout_net),
            "volatility": holdout_net.std() * 12**0.5,
            "sharpe": yu.sharpe_ratio(holdout_net, risk_free),
            "max_drawdown": holdout_net.apply(yu.max_drawdown),
            "months": len(holdout_net),
        }
    ).rename_axis("strategy")
    signals = {
        **predictions,
        **{name: scores[name].loc[scores[name].index >= HOLDOUT_START] for name in ("multi_factor_v2", "bofa_style", "revisions")},
    }
    ic = ml_models.information_coefficients(signals, returns)
    ml_ic = ml_models.ic_summary(ic).rename_axis("signal")

    # factor attribution
    factors = attribution.load_french()
    attr_strategies = [
        "momentum", "revisions", "value", "value_hist", "yu_multi_factor",
        "multi_factor_v2", "bofa_style", EQUAL_WEIGHT, BENCHMARK,
    ]
    attr = attribution.attribution_table(net, factors, attr_strategies)
    attr_ml = attribution.attribution_table(holdout_net, factors, ["ridge", "random_forest", "multi_factor_v2"]).assign(sample="holdout")
    attr = pd.concat([attr.assign(sample="full"), attr_ml], ignore_index=True)

    tables = {
        "performance_by_period": (performance, False),
        "pairwise_tests": (tests, False),
        "sensitivity": (sensitivity, False),
        "strategy_net_returns_monthly": (net, True),
        "ml_holdout_performance": (ml_performance, True),
        "ml_information_coefficients": (ml_ic, True),
        "factor_attribution": (attr, False),
    }
    for name, (table, keep_index) in tables.items():
        table.to_csv(RESULTS_DIR / f"{name}.csv", index=keep_index)

    figures.wealth_and_drawdown(net)
    figures.holdings_heatmap(targets)
    figures.value_method_picks(picks)
    figures.ml_holdout(ic, holdout_net)
    figures.attribution_alpha(attr[attr["sample"] == "full"], attr_strategies)

    columns = ["annual_return", "volatility", "sharpe", "max_drawdown"]
    for period in ("full", "development", "holdout"):
        block = performance[performance["period"] == period].set_index("strategy")
        print(f"\nNet performance, {period}: {block['start'].iloc[0]} to {block['end'].iloc[0]}")
        print(block[columns].round(3).to_string())
    print("\nML vs. composites, holdout months")
    print(ml_performance[columns].round(3).to_string())
    print("\nInformation coefficients, holdout")
    print(ml_ic.round(3).to_string())


if __name__ == "__main__":
    main()
