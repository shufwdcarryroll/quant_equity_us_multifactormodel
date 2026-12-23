import io
import urllib.request
import zipfile

import pandas as pd

# statsmodels.api loads modules that some Windows machines block, so import only these.
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant

from common import CACHE_DIR, EQUAL_WEIGHT

FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = {
    "F-F_Research_Data_5_Factors_2x3_CSV.zip": "F-F_Research_Data_5_Factors_2x3.csv",
    "F-F_Momentum_Factor_CSV.zip": "F-F_Momentum_Factor.csv",
}
CACHE_FILE = CACHE_DIR / "french_factors_monthly.csv"
FF6 = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
CAPM = ["Mkt-RF"]
HAC_LAGS = 3


def parse_monthly(text):
    """Keep the monthly block (YYYYMM rows) that precedes the annual block."""
    lines = text.splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith(","))
    rows = []
    for line in lines[header + 1 :]:
        first = line.split(",")[0].strip()
        if not (first.isdigit() and len(first) == 6):
            break
        rows.append(line)
    table = pd.read_csv(io.StringIO("\n".join([lines[header], *rows])), index_col=0)
    table.index = pd.to_datetime(table.index.astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    table.columns = [column.strip() for column in table.columns]
    return table / 100


def download_french():
    """Download french.    
    Returns:        None.    """
    frames = []
    for archive, member in FRENCH_FILES.items():
        request = urllib.request.Request(
            FRENCH_URL + archive, headers={"User-Agent": "Mozilla/5.0 (research script)"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
            frames.append(parse_monthly(bundle.read(member).decode("latin-1")))
    factors = pd.concat(frames, axis=1, join="inner")
    CACHE_DIR.mkdir(exist_ok=True)
    factors.to_csv(CACHE_FILE, index_label="date")
    return factors


def load_french(refresh=False):
    """Load french.
    
    Args:
        refresh: Description of the refresh argument.
    
    Returns:
        None.
    """
    if refresh or not CACHE_FILE.exists():
        return download_french()
    return pd.read_csv(CACHE_FILE, index_col="date", parse_dates=True)


def regress(returns, factors, columns):
    """Regress.
    
    Args:
        returns: Description of the returns argument.
        factors: Description of the factors argument.
        columns: Description of the columns argument.
    
    Returns:
        None.
    """
    data = pd.concat([returns.rename("y"), factors[columns]], axis=1, join="inner").dropna()
    model = OLS(data["y"], add_constant(data[columns])).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}
    )
    low, high = model.conf_int().loc["const"]
    row = {
        "months": int(model.nobs),
        "alpha_annual": model.params["const"] * 12,
        "alpha_ci_low": low * 12,
        "alpha_ci_high": high * 12,
        "alpha_t": model.tvalues["const"],
        "r_squared": model.rsquared,
    }
    row.update({f"beta_{c}": model.params[c] for c in columns})
    row.update({f"t_{c}": model.tvalues[c] for c in columns})
    return row


def attribution_table(net, factors, strategies):
    """Attribution table.
    
    Args:
        net: Description of the net argument.
        factors: Description of the factors argument.
        strategies: Description of the strategies argument.
    
    Returns:
        None.
    """
    rows = []
    for strategy in strategies:
        series = net[strategy].dropna()
        excess = series - factors["RF"].reindex(series.index)
        for model_name, columns in (("CAPM", CAPM), ("FF6", FF6)):
            rows.append({"strategy": strategy, "target": "excess_return", "model": model_name, **regress(excess, factors, columns)})
        if strategy != EQUAL_WEIGHT:
            active = series - net[EQUAL_WEIGHT].reindex(series.index)
            rows.append({"strategy": strategy, "target": "active_vs_equal_weight", "model": "FF6", **regress(active, factors, FF6)})
    return pd.DataFrame(rows)
