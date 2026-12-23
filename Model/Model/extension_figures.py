import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy.stats import t as student_t

from extension_analysis import LABELS, SIGNALS
from figures import GRID_STYLE, PERCENT_FORMAT, PLOT_STYLE, SECTOR_NAMES
from model import PLOTS_DIR

PERIOD_STYLES = {
    "full": ("Full period, Jul 2019 to Dec 2025", "#0072B2", -0.17),
    "holdout": ("Holdout, Jan 2022 to Dec 2025", "#D55E00", 0.17),
}
BAR_COLOR = "#0072B2"
GROUP_ENDS = ["yu_multi_factor", "bofa_style", "random_forest"]
CONFIDENCE = 0.95
POINTS_FORMAT = FuncFormatter(
    lambda value, _: f"{value * 100:.0f}".replace("-", "\N{MINUS SIGN}")
)
PERCENT_STEP = 0.05
ZERO_STYLE = {"color": "#333333", "linewidth": 0.6}
DIVIDER_STYLE = {"color": "#BBBBBB", "linewidth": 0.5}


def save_figure(fig, name):
    """Save figure.
    
    Args:
        fig: Description of the fig argument.
        name: Description of the name argument.
    
    Returns:
        None.
    """
    fig.savefig(PLOTS_DIR / f"{name}.pdf")
    fig.savefig(PLOTS_DIR / f"{name}.png", dpi=300)
    plt.close(fig)


def add_legend(fig, ax):
    """Add legend.
    
    Args:
        fig: Description of the fig argument.
        ax: Description of the ax argument.
    
    Returns:
        None.
    """
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0)
    )


def draw_periods(ax, table, column, rows, interval=None):
    """Draw periods.
    
    Args:
        ax: Description of the ax argument.
        table: Description of the table argument.
        column: Description of the column argument.
        rows: Description of the rows argument.
        interval: Description of the interval argument.
    
    Returns:
        None.
    """
    for period, (label, color, offset) in PERIOD_STYLES.items():
        values = table[table["period"] == period].reindex(rows)
        values = values.dropna(subset=[column])
        y = np.array([rows.index(name) for name in values.index]) + offset
        if interval:
            low, high = interval
            ax.hlines(y, values[low], values[high], color=color, linewidth=1)
        ax.scatter(
            values[column],
            y,
            s=26,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
            label=label,
        )
    ax.set_yticks(range(len(rows)), [LABELS[name] for name in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, **ZERO_STYLE)
    ax.grid(axis="x", **GRID_STYLE)
    for name in GROUP_ENDS:
        if name in rows[:-1]:
            ax.axhline(rows.index(name) + 0.5, **DIVIDER_STYLE)


def plot_performance(performance):
    """Plot performance.
    
    Args:
        performance: Description of the performance argument.
    
    Returns:
        None.
    """
    table = performance.set_index("strategy")
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 6), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    panels = [
        ("annual_return", "A. Net return", "Annualized net return"),
        ("sharpe", "B. Sharpe ratio", "Annualized Sharpe ratio"),
    ]
    for ax, (column, title, label) in zip(axes, panels):
        draw_periods(ax, table, column, list(LABELS))
        ax.set_xlabel(label)
        ax.set_title(title)
    axes[0].xaxis.set_major_locator(MultipleLocator(PERCENT_STEP))
    axes[0].xaxis.set_major_formatter(PERCENT_FORMAT)
    add_legend(fig, axes[0])
    save_figure(fig, "extension_performance_by_period")


def plot_signal_ic(signal_tests):
    """Plot signal ic.
    
    Args:
        signal_tests: Description of the signal_tests argument.
    
    Returns:
        None.
    """
    rank_ic = signal_tests[signal_tests["test"] == "rank_ic"].set_index("signal")
    margin = student_t.ppf(0.5 + CONFIDENCE / 2, rank_ic["months"] - 1)
    rank_ic = rank_ic.assign(
        low=rank_ic["estimate"] - margin * rank_ic["std_error"],
        high=rank_ic["estimate"] + margin * rank_ic["std_error"],
    )
    fig, ax = plt.subplots(figsize=(6.5, 5.4))
    draw_periods(ax, rank_ic, "estimate", SIGNALS, ("low", "high"))
    ax.set_xlabel("Mean monthly rank IC with next-month relative return")
    add_legend(fig, ax)
    save_figure(fig, "extension_signal_ic")


def plot_sector_differences(sectors):
    """Plot sector differences.
    
    Args:
        sectors: Description of the sectors argument.
    
    Returns:
        None.
    """
    full = sectors[sectors["period"] == "full"].pivot(
        index="sector", columns="strategy", values=["avg_weight", "active_contribution"]
    )
    pairs = [
        ("momentum", "yu_multi_factor", "momentum minus multi-factor"),
        ("value_hist", "value", "own-history value minus value"),
    ]
    panels = [
        ("avg_weight", "Weight", "Average weight gap (percentage points)"),
        ("active_contribution", "Return", "Return gap (percentage points a year)"),
    ]
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 6.6), gridspec_kw={"hspace": 0.5, "wspace": 0.45}
    )
    letters = iter("ABCD")
    for row, (left, right, name) in zip(axes, pairs):
        gap = full.xs(left, axis=1, level=1) - full.xs(right, axis=1, level=1)
        gap = gap.sort_values("avg_weight")
        labels = [SECTOR_NAMES[ticker] for ticker in gap.index]
        for ax, (column, title, unit) in zip(row, panels):
            ax.barh(labels, gap[column], height=0.6, color=BAR_COLOR)
            ax.set_axisbelow(True)
            ax.axvline(0, **ZERO_STYLE)
            ax.grid(axis="x", **GRID_STYLE)
            ax.tick_params(axis="y", length=0)
            ax.xaxis.set_major_formatter(POINTS_FORMAT)
            ax.set_xlabel(unit)
            ax.set_title(f"{next(letters)}. {title}, {name}")
    save_figure(fig, "extension_sector_differences")


def plot_factor_alpha(attribution):
    """Plot factor alpha.
    
    Args:
        attribution: Description of the attribution argument.
    
    Returns:
        None.
    """
    ff6 = attribution[attribution["model"] == "FF6"]
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 6), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    panels = [
        ("excess_return", "A. Alpha of excess return"),
        ("active_vs_equal_weight", "B. Alpha of return minus equal weight"),
    ]
    for ax, (target, title) in zip(axes, panels):
        table = ff6[ff6["target"] == target].set_index("strategy")
        interval = ("alpha_ci_low", "alpha_ci_high")
        draw_periods(ax, table, "alpha_annual", list(LABELS), interval)
        ax.xaxis.set_major_locator(MultipleLocator(PERCENT_STEP))
        ax.xaxis.set_major_formatter(PERCENT_FORMAT)
        ax.set_xlabel("Annualized FF6 alpha")
        ax.set_title(title)
    add_legend(fig, axes[0])
    save_figure(fig, "extension_factor_alpha")


def create_figures(performance, signal_tests, attribution, sectors):
    """Create figures.
    
    Args:
        performance: Description of the performance argument.
        signal_tests: Description of the signal_tests argument.
        attribution: Description of the attribution argument.
        sectors: Description of the sectors argument.
    
    Returns:
        None.
    """
    plt.rcParams.update(PLOT_STYLE)
    plot_performance(performance)
    plot_signal_ic(signal_tests)
    plot_sector_differences(sectors)
    plot_factor_alpha(attribution)
