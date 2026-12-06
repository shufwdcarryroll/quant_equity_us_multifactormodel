# US Equity Multi-Factor Model

This capstone evaluates whether a rules-based strategy that ranks US sector ETFs
using momentum, volatility, trend, value, quality, and earnings-revision signals
can improve on simple benchmarks after estimated trading costs. The analysis
also compares individual signals and walk-forward machine-learning models.
Results are historical research findings, not investment advice or evidence of
future performance.

## Run the analysis

Use Python 3.10 or later. From the repository root, create an environment and
install the listed dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the primary analysis:

```bash
python Model/Model_1/main.py
```

It reads the committed input data under `data/` and writes tables to
`Model/Model_1/results/` and figures to `Model/Model_1/plots/`. The report for
the original sector-factor backtest, including figures and its evaluation
method, is [`Model/Model/REPORT.md`](Model/Model/REPORT.md). To rerun that
backtest instead:

```bash
python Model/Model/main.py
```

It writes its outputs to `Model/Model/results/` and `Model/Model/plots/`.

Run the automated checks one model directory at a time:

```bash
python -m pytest -q Model/Model_1
python -m pytest -q Model/Model
```

Both analyses use existing prepared data. The extraction scripts at the
repository root require an authorized WRDS account and an available WRDS
connection. They are separate from running the analyses above:

```bash
python main.py
python download_fundamentals.py
python download_earnings_revisions.py
```

`main.py` extracts ETF data and creates the initial price-factor outputs;
the other scripts create sector fundamentals and earnings-revision inputs.
`discover_wrds_data.py` and `inscpect_fundaments.py` are discovery/inspection
utilities, not required to run the analyses. Run these commands from the
repository root so their relative `data/` paths resolve correctly.

## Repository layout

- `Model/Model/` — baseline factor backtest, tests, report, results, and figures.
- `Model/Model_1/` — extended analysis, including own-history signals, earnings
  revisions, walk-forward ML, attribution, tests, results, and figures.
- `data/raw/` — source and review datasets.
- `data/processed/` — prepared sector-level input data.
- `data/results/` — outputs from the root ETF extraction/backtest script.
- `download_*.py`, `discover_wrds_data.py` — WRDS data-access utilities.

## Data access and use

The project team obtained the committed CRSP market data and the
Compustat-derived financial-ratio and IBES earnings-revision inputs through
the University of Michigan's WRDS subscription. This describes how the team
accessed the data; it does not itself grant permission to redistribute them.
The data remain subject to the applicable WRDS and provider terms. Confirm
that those terms and the university permit public redistribution before
publishing or sharing this repository with the data files. If you are an
authorized user and the files are unavailable, obtain them through your
institution's WRDS access.

The Fama-French factor series is from the
[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html);
the attribution code downloads and caches the monthly factor files when the
cache is absent. Respect the source's terms when reusing or redistributing it.

## Method and limitations

The analyses use monthly sector ETF returns, lagged signals, and estimated
transaction costs. The reports and code document the test periods and
evaluation approach. The sample is limited, sector-level accounting and
analyst data are proxies rather than ETF-constituent signals, and several
backtest inputs and assumptions can affect results. In particular, the
walk-forward holdout has been examined during project development and is not
a pristine untouched test set. See the report and analysis code before
interpreting or reusing the reported performance.

## Code and data attribution

The extended analysis reuses the baseline backtest functions in
[`Model/Model/model.py`](Model/Model/model.py), as noted in
[`Model/Model_1/README.md`](Model/Model_1/README.md). Fama-French factor data
is attributed above and its source is identified in
[`Model/Model_1/attribution.py`](Model/Model_1/attribution.py). The WRDS
extraction scripts identify the source tables and aggregation choices in
their docstrings. Check each upstream data and code license before reuse.
