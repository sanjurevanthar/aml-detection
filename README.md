# Money Laundering Classification in Bank Transactions Using Machine Learning

EAS 510 Project 2: rule-based engine (PySpark on Databricks) vs ML models
(logistic regression, random forest, LightGBM, isolation forest) on the IBM AML HI-Small dataset.

**Research question:** if investigators can only review the top 1% of transactions,
can our best ML model catch at least 2x more money laundering than a rule-based system?

**Answer (test set, days 8-9):** yes. LightGBM catches **540 of 956** laundering cases in the
top 1% (recall 56.5%). The Spark rule engine catches **7 of 956** (recall 0.7%). That is about
77x more, far above the 2x bar. See [Results](#results).

## Architecture

Two detectors, one fair test. Both score the **same test transactions**, and both are
judged against the same ground truth column, `is_laundering`.

```mermaid
flowchart TD
    A["HI-Small_Trans.csv<br/>5.08M transactions"] --> B

    subgraph DBX["Databricks (PySpark)"]
        B["01_ingest<br/>clean columns, build keys + txn_id"] --> C["02_split<br/>train / val / test by day"]
        C --> D["03_rules_engine<br/>rule flags + rule_score"]
        D --> F["04_export<br/>write Parquet"]
    end

    F --> G["Parquet files (data/export/, git-ignored)"]

    subgraph LOCAL["Laptop (Python)"]
        G --> H["src/features_rf.py<br/>past-only, order-safe features"]
        H --> I["notebooks/*_impl.ipynb<br/>RF, LightGBM, Isolation Forest, LogReg<br/>tuned on validation"]
        I --> K["notebooks/compare.ipynb<br/>pick winner on validation,<br/>score test once"]
    end

    D --> K
    K --> L["results/<br/>CSV tables + figures"]
```

### What each step does

| Step | File | Plain-English job |
|---|---|---|
| 1 | `databricks/01_ingest.py` | Read the raw CSV, give columns clean names, build `from_key` / `to_key` (bank + account) and a unique `txn_id`, save the Delta table `workspace.aml.transactions`. |
| 2 | `databricks/02_split.py` | Add `day`, `split` (train days 0-5, val days 6-7, test days 8-17, same as `src/split.py`) and `is_tail`, by **day**, once, so rules and ML are tested on identical rows. |
| 3 | `databricks/03_rules_engine.py` | Flag each transaction with 9 simple rules and sum them into `rule_score`. This is the baseline. |
| 4 | `databricks/04_export.py` | Write `transactions.parquet` and `rules_scored.parquet` to a Unity Catalog volume so the ML side can load them. |
| 5 | `src/features_rf.py`, `notebooks/*_impl.ipynb` | Build 20 past-only features (pandas), train and tune each model on validation, save `results/<model>_val_metrics.json`. |
| 6 | `notebooks/compare.ipynb` | Read all the validation metrics, pick the winner, score it and the rules on the same test rows, write the tables and figures. |

### Design decisions

- **Time-based split, saved once.** Predicting the future from the past is the real use
  case. A random split would leak future behavior into training.
- **One source of truth for the split.** `02_split` creates it; `src/split.py` matches it
  exactly (checked by row counts); rules and ML both use it.
- **Train-only statistics.** Thresholds (such as the 99th-percentile amount) are learned
  on train days only.
- **Order-safe features.** Timestamps are only to the minute, and the row order inside a
  minute in the raw file carries label signal. Features use only strictly earlier minutes,
  and `assert_order_invariant` checks this by shuffling rows within each minute. Without this
  fix, validation PR-AUC looked about twice as good (0.45 vs 0.22), but it was a leak.
- **Test set used once.** Models are chosen on validation; the test set is only scored at the end.
- **Join on `txn_id`.** Rule scores and ML scores are matched row by row.
- **Parquet as the hand-off format.** Spark writes it, pandas reads it quickly.
- **Metrics:** PR-AUC (main), recall@top 1%, precision@top 1%, precision@100, ROC-AUC.
  Never accuracy, since only 1 in 1,000 transactions is laundering.

### Data

- Source: [IBM Transactions for Anti-Money Laundering (Kaggle)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), file `HI-Small_Trans.csv`.
- Download locally: `uv run python ml/download_data.py` (saves to `data/raw/`, git-ignored).
- Upload to Databricks: `/Volumes/workspace/default/raw_data/HI-Small_Trans.csv`.
- The Spark export goes to `/Volumes/workspace/aml/exports`; download it into `data/export/`
  (git-ignored) before running `compare.ipynb`.

| Split | Days | Rows | Laundering |
|---|---|---|---|
| Train | 0-5 | 3,248,921 | ~2,500 |
| Validation | 6-7 | 965,524 | 1,036 |
| Test | 8-17 | 863,900 | 1,611 (956 in days 8-9) |

Days 10-17 are a sparse tail (~1,100 rows, ~58% laundering) that looks like a data artifact.
Headline test numbers use days 8-9 only; the all-days view is also reported.

## How to reproduce

1. Run the Databricks notebooks `01` to `04` in order, then download the Parquet files to `data/export/`.
2. Run each notebook in `notebooks/*_impl.ipynb` (restart the kernel after any change in `src/`).
   Each writes `results/<model>_val_metrics.json`.
3. Run `notebooks/compare.ipynb`. It writes the CSVs and figures below.

## Results

### Where the CSV files come from

`results/validation_leaderboard.csv`, `results/final_comparison.csv` and `results/review_budget.csv`
are **generated by `notebooks/compare.ipynb`** (the `to_csv` cells). They are built from:

- `results/<model>_val_metrics.json`: written by each model notebook (validation scores);
- `data/export/*.parquet`: the Spark export (test rows and `rule_score`).

They are listed in `.gitignore` because CI forbids committing CSVs, so regenerate them by re-running
the comparison notebook. The figures (`results/figures/*.png`) and the JSON metrics are committed.

### 1. Model selection (validation, days 6-7, 1,036 laundering cases; higher is better)

| Model | Variant | PR-AUC | ROC-AUC | Recall@top 1% | Precision@100 |
|---|---|---|---|---|---|
| **LightGBM** | baseline | **0.224** | 0.982 | **0.745** | **0.58** |
| LightGBM | tuned | 0.221 | 0.981 | 0.707 | 0.57 |
| Random Forest | tuned | 0.162 | 0.963 | 0.697 | 0.38 |
| Random Forest | baseline | 0.132 | 0.975 | 0.584 | 0.37 |
| Logistic Regression | tuned | 0.051 | 0.947 | 0.317 | 0.21 |
| Isolation Forest | tuned | 0.005 | 0.763 | 0.090 | 0.00 |

LightGBM wins. Tuning gave no meaningful gain over the baseline. Isolation Forest is
unsupervised and performs close to random, as expected. Logistic Regression is from a teammate;
`compare.ipynb` must be re-run to include it in the leaderboard CSV and figure.

![Validation leaderboard](results/figures/validation_leaderboard.png)

### 2. Final comparison: LightGBM vs Spark rule engine (test, top 1% review budget; higher is better)

| View | Model | PR-AUC | ROC-AUC | Recall@top 1% | Precision@top 1% | Precision@100 |
|---|---|---|---|---|---|---|
| Days 8-9 (main) | **LightGBM** | **0.093** | **0.974** | **0.565** | **0.063** | **0.26** |
| Days 8-9 (main) | Spark rule engine | 0.001 | 0.470 | 0.007 | 0.001 | 0.00 |
| All test days | LightGBM | 0.159 | 0.978 | 0.584 | 0.109 | 0.37 |
| All test days | Spark rule engine | 0.002 | 0.444 | 0.006 | 0.001 | 0.00 |

The rules rank about as well as random (ROC-AUC 0.47). LightGBM's recall drops from 74.5% on
validation to 56.5% on test, which is normal when predicting a later period.

### 3. Review budget (test days 8-9, 956 laundering cases)

| Review budget | Transactions reviewed | LightGBM caught (recall) | Rules caught (recall) |
|---|---|---|---|
| Top 0.5% | 4,313 | 409 (42.8%) | 4 (0.4%) |
| Top 1% | 8,627 | 540 (56.5%) | 7 (0.7%) |
| Top 2% | 17,255 | 669 (70.0%) | 17 (1.8%) |
| Top 5% | 43,139 | 803 (84.0%) | 32 (3.4%) |

![Gains and PR curve](results/figures/test_gains_and_pr.png)

### 4. What the winner learned

The largest features are payment format ACH (~30% of importance), time since the account's last
transaction (sender and receiver, ~26% together), amount (~11%), and the sender's number of
earlier transactions (~10%).

![Feature importance](results/figures/winner_feature_importance.png)

### Rule-engine baseline details (Databricks)

- **Dashboard:** [Rule engine baseline dashboard](https://dbc-d3eb941a-e954.cloud.databricks.com/dashboardsv3/01f1e3e27b141734bc19c5b4e279a62b/published?o=7474655710448676)
  (requires access to the Databricks workspace; if you cannot open it, use the PDF below).
- **PDF copy of the dashboard:** [reports/Aml Dashboard 2026-11-19 01_28_49 2026-11-19 06_52.pdf](reports/Aml%20Dashboard%202026-11-19%2001_28_49%202026-11-19%2006_52.pdf)
- **Notebook:** [databricks/03_rules_engine.py](databricks/03_rules_engine.py)

On the validation split the rules catch 11 of 1,036 laundering cases in the top 1% (recall
1.06%). About two thirds of laundering cases score 0 (no rule fires).

## Limitations

- **Synthetic data.** IBM generates laundering by injecting known patterns, so results do not
  predict real-bank performance.
- **No graph features.** Published models on this dataset use graph patterns (fan-in/out,
  cycles) and reach minority-class F1 of about 0.63-0.68 ([Altman et al., 2023](https://arxiv.org/abs/2306.16424)).
  Our LightGBM reaches about 0.19 (days 8-9) to 0.26 (all test days) because it only sees each
  account's own history. Graph-style features are the most promising next step.
- **Few positives.** 956 test positives means the recall estimate is uncertain; a bootstrap
  interval would quantify it.

## Report

The project write-up is in [report.md](report.md).
