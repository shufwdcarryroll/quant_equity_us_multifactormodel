# Model_1

This builds on the baseline backtest in `Model/Model/`. The code imports its
backtest functions, so the strategies use the same rules: top 3 sectors,
monthly rebalance, 10 bps costs, and the same months (Jul 2019 – Dec 2025).

## What I added

1. **Value and quality vs. each sector's own history.** Yu's version ranks sectors against each other, which picks Financials and Energy almost every month (Kyle's concern). This compares each sector to its own past instead.
2. **Earnings revisions factor.** Up vs. down EPS revisions from IBES. The data was already in the repo but wasn't being used.
3. **ML models.** Ridge and random forest, trained walk-forward and tested on 2022–2025.
4. **Factor attribution.** A regression on the Fama-French factors to check whether any strategy adds anything beyond standard factor exposure.
5. **Updated charts based on Kyle's feedback.** Holdings heatmap, highlighted wealth chart with the test years shaded, and drawdowns.

## How to run

From the repository root, install the dependencies listed in
[`requirements.txt`](../../requirements.txt), then run:

```bash
python Model/Model_1/main.py
```

It saves tables to `Model/Model_1/results/` and charts to
`Model/Model_1/plots/`. If the cached Fama-French data file is missing, the
attribution step downloads the monthly factors from the Kenneth French Data
Library; an internet connection is then required.

To run the checks that make sure nothing uses future data:

```bash
python -m pytest Model/Model_1
```

Run this one folder at a time. `Model/Model` has a test file with the same
name, and pytest won't load both in one run.

## Results

Annual return after costs:

| Strategy | Jul 2019 – Dec 2025 | 2022 – 2025 |
|---|---:|---:|
| Earnings Revisions | 17.7% | 12.0% |
| Momentum | 14.6% | 12.7% |
| Mom + Revisions + Value | 13.5% | 12.6% |
| Multi-Factor (Yu) | 9.1% | 5.1% |
| Multi-Factor v2 (with own-history value/quality + revisions) | 9.8% | 6.4% |
| Value vs. own history | 5.5% | 3.6% |
| Equal Weight | 12.4% | 8.3% |
| SPY | 15.6% | 11.0% |

Main takeaways:

- **Own-history value spreads out the picks but performs worse.** In this period, sectors that looked cheap compared to their own history kept getting cheaper.
- **Earnings revisions is the best single signal**, but the gap over equal weight isn't statistically significant (p = 0.22).
- **ML didn't add much.** Ridge did about as well as using revisions alone.
- **No strategy has a reliable positive alpha** once you control for the Fama-French factors.

So far, simpler strategies hold up as well as or better than the complicated ones.

## Notes

- Our data only starts in 2018, so the sample is short and "own history" early on is only 1–2 years.
- We've looked at the 2022–2025 results a lot, so they're not a fully clean out-of-sample test anymore.
- The baseline model resolves its input data from the repository-level `data/`
  directory. This extended analysis uses that same data.
- Fama-French factor data is from the Kenneth French Data Library. A copy is
  cached in `Model/Model_1/data/`.
