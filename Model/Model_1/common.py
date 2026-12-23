import importlib.util
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
RESULTS_DIR = HERE / "results"
PLOTS_DIR = HERE / "plots"
CACHE_DIR = HERE / "data"


def _load_yu_model():
    """Load yu model.    
    Returns:        None.    """
    path = REPO / "Model" / "Model" / "model.py"
    spec = importlib.util.spec_from_file_location("yu_model", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["yu_model"] = module
    # Do not leave a __pycache__ folder behind in Yu's directory.
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    # Yu's DATA_DIR points to Model/data, which doesn't exist. Use the shared data folder.
    module.DATA_DIR = REPO / "data"
    return module


yu = _load_yu_model()

SECTORS = yu.SECTORS
BENCHMARK = yu.BENCHMARK
EQUAL_WEIGHT = yu.EQUAL_WEIGHT
HOLDOUT_START = yu.HOLDOUT_START

LABELS = {
    "momentum": "Momentum",
    "low_volatility": "Low Volatility",
    "trend": "Trend",
    "value": "Value (vs. other sectors)",
    "quality": "Quality (vs. other sectors)",
    "yu_multi_factor": "Multi-Factor (Yu)",
    "value_hist": "Value (vs. own history)",
    "quality_hist": "Quality (vs. own history)",
    "revisions": "Earnings Revisions",
    "multi_factor_v2": "Multi-Factor v2",
    "bofa_style": "BofA-Style (Mom + Rev + Value)",
    "ridge": "Ridge (ML)",
    "random_forest": "Random Forest (ML)",
    "equal_weight": "Equal Weight",
    "SPY": "SPY",
}

SECTOR_NAMES = {
    "XLB": "Materials",
    "XLC": "Comm. Services",
    "XLE": "Energy",
    "XLF": "Financials",
    "XLI": "Industrials",
    "XLK": "Info. Tech",
    "XLP": "Cons. Staples",
    "XLRE": "Real Estate",
    "XLU": "Utilities",
    "XLV": "Health Care",
    "XLY": "Cons. Disc.",
}


def load_inputs():
    """Monthly returns, daily returns, Yu's ratio tables and the risk-free rate."""
    return yu.load_inputs()


def load_raw_panel():
    """Raw sector ratios and revision counts as date x ticker tables."""
    path = yu.DATA_DIR / "processed" / "sector_factor_panel.csv"
    panel = pd.read_csv(path, parse_dates=["date"])
    panel = panel[panel["ticker"].isin(SECTORS)]
    columns = [
        "pe",
        "book_to_market",
        "dividend_yield",
        "roe",
        "roa",
        "gross_profitability",
        "debt_to_assets",
        "revisions_up",
        "revisions_down",
    ]
    raw = {
        column: panel.pivot(index="date", columns="ticker", values=column)[SECTORS]
        for column in columns
    }
    # pe is filtered to (0, 150] during extraction, so the inverse is safe.
    raw["earnings_yield"] = 1 / raw["pe"]
    return raw
