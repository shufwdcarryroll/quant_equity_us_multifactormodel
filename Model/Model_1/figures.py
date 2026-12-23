import matplotlib

matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from common import BENCHMARK, EQUAL_WEIGHT, HOLDOUT_START, LABELS, PLOTS_DIR, SECTOR_NAMES, SECTORS

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BENCH_GRAY = "#8c8c8c"
BACKGROUND_GRAY = "#d0d0d0"
EMPTY_CELL = "#f0f0f0"
HOLDOUT_FILL = "#f4f4f4"

HIGHLIGHT = {
    "multi_factor_v2": dict(color=BLUE, lw=2.2),
    "bofa_style": dict(color=AQUA, lw=2.0),
    "yu_multi_factor": dict(color=ORANGE, lw=2.0),
    EQUAL_WEIGHT: dict(color=BENCH_GRAY, lw=1.8),
    BENCHMARK: dict(color=TEXT, lw=1.8, ls="--"),
}

plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "text.color": TEXT,
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": "#bdbdbd",
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def _grid(ax, axis="y"):
    """Grid.
    
    Args:
        ax: Description of the ax argument.
        axis: Description of the axis argument.
    
    Returns:
        None.
    """
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _shade_holdout(ax, end):
    """Shade holdout.
    
    Args:
        ax: Description of the ax argument.
        end: Description of the end argument.
    
    Returns:
        None.
    """
    ax.axvspan(HOLDOUT_START, end, color=HOLDOUT_FILL, zorder=0, lw=0)


def _save(fig, name):
    """Save.
    
    Args:
        fig: Description of the fig argument.
        name: Description of the name argument.
    
    Returns:
        None.
    """
    PLOTS_DIR.mkdir(exist_ok=True)
    fig.savefig(PLOTS_DIR / f"{name}.png")
    plt.close(fig)


def wealth_and_drawdown(net):
    """Wealth and drawdown.
    
    Args:
        net: Description of the net argument.
    
    Returns:
        None.
    """
    wealth = 100 * (1 + net).cumprod()
    start = net.index[0] - pd.offsets.MonthEnd(1)
    wealth.loc[start] = 100.0
    wealth = wealth.sort_index()
    drawdown = wealth / wealth.cummax() - 1
    end = wealth.index[-1]

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(11, 7.4), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]}
    )
    for ax in (top, bottom):
        _shade_holdout(ax, end)
        _grid(ax)
    background = [c for c in net.columns if c not in HIGHLIGHT]
    for column in background:
        top.plot(wealth.index, wealth[column], color=BACKGROUND_GRAY, lw=1.0, zorder=1)
    for column, style in HIGHLIGHT.items():
        top.plot(wealth.index, wealth[column], zorder=3, **style)
        bottom.plot(drawdown.index, 100 * drawdown[column], zorder=3, **style)

    # End-of-line values, nudged apart so they do not collide.
    finals = wealth.iloc[-1][list(HIGHLIGHT)].sort_values()
    positions, last = [], -np.inf
    for value in finals:
        last = max(value, last + 7)
        positions.append(last)
    for (column, value), y in zip(finals.items(), positions):
        top.annotate(
            f"${value:,.0f}", (end, value), xytext=(end + pd.Timedelta(days=25), y),
            va="center", fontsize=9, color=TEXT, annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color=BACKGROUND_GRAY, lw=0.6),
        )
    handles = [Line2D([], [], label=LABELS[c], **s) for c, s in HIGHLIGHT.items()]
    handles.append(Line2D([], [], color=BACKGROUND_GRAY, lw=1.0, label="Other single-factor strategies"))
    top.legend(handles=handles, loc="upper left", fontsize=9)
    top.set_ylabel("Value of $100, net of 10 bps costs")
    top.set_title(f"A. Growth of $100, {net.index[0]:%b %Y} to {net.index[-1]:%b %Y}")
    top.text(HOLDOUT_START + pd.Timedelta(days=20), top.get_ylim()[1] * 0.985,
             "Out-of-sample (2022 onward)", va="top", fontsize=9, color=TEXT_2)
    bottom.set_ylabel("Drawdown, %")
    bottom.set_title("B. Drawdown from previous peak")
    fig.tight_layout()
    _save(fig, "strategy_wealth_drawdown")


def holdings_heatmap(targets, names=("yu_multi_factor", "multi_factor_v2", "bofa_style")):
    """Holdings heatmap.
    
    Args:
        targets: Description of the targets argument.
        names: Description of the names argument.
    
    Returns:
        None.
    """
    order = list(reversed(SECTORS))
    fig, axes = plt.subplots(len(names), 1, figsize=(12, 2.35 * len(names) + 0.6), sharex=True)
    cmap = ListedColormap([EMPTY_CELL, BLUE])
    for ax, name in zip(axes, names):
        held = targets[name].gt(0)[order]
        dates = held.index
        edges = dates.append(pd.DatetimeIndex([dates[-1] + pd.offsets.MonthEnd(1)]))
        date_edges = matplotlib.dates.date2num(edges)
        ax.pcolormesh(date_edges, np.arange(len(order) + 1), held.T.astype(int).to_numpy(),
                      cmap=cmap, vmin=0, vmax=1, edgecolors="white", linewidth=0.6)
        locator = matplotlib.dates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(locator))
        ax.set_yticks(np.arange(len(order)) + 0.5)
        ax.set_yticklabels([SECTOR_NAMES[t] for t in order], fontsize=8.5)
        ax.axvline(matplotlib.dates.date2num(HOLDOUT_START), color=TEXT, lw=1.0, ls=":")
        share = held.mean()
        for i, ticker in enumerate(order):
            ax.text(date_edges[-1] + 20, i + 0.5, f"{share[ticker]:.0%}",
                    va="center", fontsize=8.5, color=TEXT_2)
        switches = held.ne(held.shift()).iloc[1:].sum(axis=1).div(2).mean()
        ax.set_title(f"{LABELS[name]}: avg. {switches:.1f} of 3 holdings change each month", fontsize=10.5)
        ax.tick_params(axis="y", length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].text(1.0, 1.08, "% of months held", transform=axes[0].transAxes,
                 ha="left", fontsize=8.5, color=TEXT_2)
    fig.suptitle("Sectors held each month (blue = in the top 3); dotted line = start of out-of-sample period",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    _save(fig, "holdings_heatmap")


def value_method_picks(rates):
    """Value method picks.
    
    Args:
        rates: Description of the rates argument.
    
    Returns:
        None.
    """
    order = rates.sort_values("value").index[::-1]
    labels = [SECTOR_NAMES[t] for t in order]
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, (cross, own, title) in zip(
        axes, [("value", "value_hist", "A. Value"), ("quality", "quality_hist", "B. Quality")]
    ):
        ax.barh(y - 0.2, 100 * rates.loc[order, cross], height=0.38, color=BENCH_GRAY,
                label="vs. other sectors (Yu)", edgecolor="white", linewidth=1)
        ax.barh(y + 0.2, 100 * rates.loc[order, own], height=0.38, color=BLUE,
                label="vs. own history (new)", edgecolor="white", linewidth=1)
        ax.set_xlim(0, 105)
        ax.set_xlabel("% of months the sector is a top-3 pick")
        ax.set_title(title)
        _grid(ax, "x")
        ax.tick_params(axis="y", length=0)
    # The axes share y, so set ticks and invert once.
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", fontsize=9)
    fig.suptitle("Scoring against other sectors picks Financials and Energy almost every month",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, "value_method_picks")


def ml_holdout(ic, net):
    """Ml holdout.
    
    Args:
        ic: Description of the ic argument.
        net: Description of the net argument.
    
    Returns:
        None.
    """
    styles = {
        "multi_factor_v2": dict(color=BLUE, lw=2.2),
        "ridge": dict(color=ORANGE, lw=2.0),
        "random_forest": dict(color=AQUA, lw=2.0),
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
    for name, style in styles.items():
        series = ic[name].dropna()
        left.plot(series.index, series.cumsum(), label=f"{LABELS[name]} (mean IC {series.mean():+.3f})", **style)
    left.axhline(0, color=TEXT_2, lw=0.8)
    left.set_title("A. Cumulative rank IC, 2022 onward")
    left.set_ylabel("Running sum of monthly Spearman IC")
    left.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
    _grid(left)

    wealth = 100 * (1 + net).cumprod()
    for name in [*styles, EQUAL_WEIGHT, BENCHMARK]:
        style = styles.get(name) or HIGHLIGHT[name]
        right.plot(wealth.index, wealth[name], label=f"{LABELS[name]}  ${wealth[name].iloc[-1]:,.0f}", **style)
    right.set_title("B. Growth of $100 over the same months")
    right.set_ylabel("Value of $100, net of costs")
    right.legend(fontsize=9, loc="upper left")
    _grid(right)
    for ax in (left, right):
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    fig.tight_layout()
    _save(fig, "ml_holdout")


def attribution_alpha(table, strategies):
    """Attribution alpha.
    
    Args:
        table: Description of the table argument.
        strategies: Description of the strategies argument.
    
    Returns:
        None.
    """
    panels = [
        ("excess_return", "A. FF6 alpha of excess return"),
        ("active_vs_equal_weight", "B. FF6 alpha of return minus equal weight"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(strategies) + 1.6), sharey=True)
    y = np.arange(len(strategies))
    for ax, (target, title) in zip(axes, panels):
        rows = table[(table["model"] == "FF6") & (table["target"] == target)].set_index("strategy")
        for i, name in enumerate(strategies):
            if name not in rows.index:
                continue
            row = rows.loc[name]
            ax.plot([100 * row.alpha_ci_low, 100 * row.alpha_ci_high], [i, i], color=BACKGROUND_GRAY, lw=2.5,
                    solid_capstyle="round")
            ax.plot(100 * row.alpha_annual, i, "o", color=BLUE, ms=8, mec="white", mew=1.5)
            ax.text(1.0, i, f"R² {row.r_squared:.2f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8.5, color=TEXT_2)
        ax.axvline(0, color=TEXT_2, lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Annualized alpha, % (dot) with 95% interval (bar)")
        _grid(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABELS[s] for s in strategies])
    axes[0].invert_yaxis()
    fig.suptitle("After controlling for the Fama-French factors and momentum, no strategy shows reliable positive alpha",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, "attribution_alpha")
