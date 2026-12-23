from extension_analysis import (
    LABELS,
    build_strategies,
    evaluate_strategies,
    factor_attribution,
    sector_contributions,
    signal_correlations,
    signal_tests,
)
from extension_figures import create_figures
from model import PLOTS_DIR, RESULTS_DIR


def main():
    """Main.    
    Returns:        None.    """
    RESULTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)

    returns, risk_free, signals, targets, strategies, rebalances = build_strategies()
    performance, tests = evaluate_strategies(strategies, rebalances, risk_free)
    attribution = factor_attribution(strategies)
    signal_table = signal_tests(signals, returns)
    sectors = sector_contributions(targets, returns, strategies.index)

    indexed_tables = {
        "extension_net_returns_monthly": strategies.rename_axis("date"),
        "extension_signal_correlations": signal_correlations(signals),
    }
    plain_tables = {
        "extension_performance": performance,
        "extension_comparison_tests": tests,
        "extension_factor_attribution": attribution,
        "extension_signal_tests": signal_table,
        "extension_sector_contributions": sectors,
    }
    for name, table in indexed_tables.items():
        table.to_csv(RESULTS_DIR / f"{name}.csv")
    for name, table in plain_tables.items():
        table.to_csv(RESULTS_DIR / f"{name}.csv", index=False)

    create_figures(performance, signal_table, attribution, sectors)

    summary = performance.pivot(
        index="strategy", columns="period", values=["annual_return", "sharpe"]
    )
    summary = summary.reindex(list(LABELS)).drop(columns="development", level=1)
    first, last = strategies.index[[0, -1]]
    print(f"Net performance {first:%Y-%m} to {last:%Y-%m}")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
