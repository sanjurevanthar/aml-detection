# Money Laundering Classification in Bank Transactions: Rule-Based Engine vs Machine Learning

EAS 510 Project 2 | Team: TODO (names) | Date: December 2026

---

## 1. Abstract

Banks can manually review only a tiny share of their transactions, so the practical question in anti-money-laundering (AML) work is how many true laundering cases land in a fixed review budget. We ask: if investigators can review only the top 1% of transactions, can our best machine learning (ML) model catch at least 2x more laundering than a rule-based system? We use the synthetic IBM HI-Small transaction data (5,078,345 transfers, about 0.1% laundering) and split it by time: days 0-5 for training, 6-7 for validation and 8-17 for testing. The baseline is a nine-rule Spark engine with thresholds learned on training rows only. We compare it with Logistic Regression, Random Forest, LightGBM and Isolation Forest, all using order-safe, past-only features. On test days 8-9 (956 laundering cases), LightGBM catches 540 cases (56.5% recall) in the top 1% of transactions, versus 7 (0.7%) for the rule engine, about 77 times more, far above the 2x bar. LightGBM reaches PR-AUC 0.093 on these days (0.159 on all test days) against 0.001 for the rules. We also document a leakage finding: row order within a minute carried label signal and inflated validation PR-AUC from about 0.21 to about 0.45 until we removed it. The main limitations are that the data is synthetic and that we use no graph features, so results do not predict performance at a real bank.

---

## 2. Introduction

### 2.1 Problem and motivation

Money laundering disguises the origin of illegally obtained funds by moving them through the financial system. Banks are legally required to monitor transactions and report suspicious activity, but the volume is enormous and genuine laundering is extremely rare, on the order of one transaction in a thousand in our data. Investigators can examine only a small fraction of transactions, so a detection system is only useful if it puts the truly suspicious cases at the top of the queue.

Traditional AML systems are rule-based: fixed thresholds on amounts, counts or velocity (for example, transfers just below a $10,000 reporting threshold). Rules are transparent and easy to audit, but they rely on fixed cut-offs applied to weak individual signals, they are easy for criminals to evade once known, and they generate many false alarms. ML models can combine many weak signals, which suggests they should rank transactions better. This project tests that claim with a controlled comparison.

### 2.2 Scope

In scope: one dataset (IBM HI-Small), five detectors (one rule engine and four ML models), and one fixed review budget (the top 1% of transactions by score), with supporting budgets of 0.5%, 2% and 5%. Out of scope: real bank data, graph neural networks, and any deployment or real-time concerns.

### 2.3 Research question

> If investigators can only review the top 1% of transactions, can our best ML model catch at least 2x more money laundering than a rule-based system?

**Hypothesis.** The best ML model's recall at the top 1% is at least twice the rule engine's recall at the top 1% on the same held-out test rows. The answer counts as "yes" if the ratio of caught laundering cases is 2 or more on the main test window (days 8-9), and "no" if it is below 2. Both systems are scored on identical test rows with the same budget.

---

## 3. Background and Related Work

### 3.1 Concepts

- **Money laundering** is usually described in three stages: *placement* (getting illicit cash into the system), *layering* (moving it through many transfers to hide the trail) and *integration* (returning it as apparently legitimate funds).
- **Class imbalance.** Only about 0.1% of transactions are laundering. A model that labels everything "legitimate" is 99.9% accurate and catches nothing, which is why we never use accuracy.
- **PR-AUC** is the area under the precision-recall curve. It focuses on how well the rare positive class is ranked and is our main metric. Its baseline value equals the positive rate, which is near 0.001 here.
- **Recall@top-k** is the share of all laundering cases that appear among the k% highest-scored transactions. **Precision@top-k** is the share of those flagged transactions that are truly laundering. A case is "caught" only if it is flagged in the top 1% and truly laundering.
- **Time-based vs random splits.** A random split lets the model train on transactions from the same period it is tested on. A time split trains on the past and tests on the future, which matches deployment.
- **Data leakage** occurs when information unavailable at prediction time enters the features or model selection, producing results that look better than they can be in practice.

### 3.2 Prior approaches

*Rule-based AML systems* apply thresholds and patterns such as structuring just under $10,000 or unusually high transaction velocity. They are the industry standard because they are explainable, but they are brittle and produce high false-positive rates.

*Classical ML* (logistic regression, random forests, gradient-boosted trees such as LightGBM; Ke et al., 2017; Pedregosa et al., 2011) learns combinations of features from labeled history and handles non-linear interactions well.

*Graph methods* exploit the network structure of laundering: fan-in and fan-out, scatter-gather patterns and cycles. Altman et al. (2023) introduced the synthetic benchmark we use and reported results for gradient boosting with graph features and for graph neural networks. Published minority-class F1 on HI-Small is about 63 for XGBoost with graph features and about 68 for a graph neural network (Multi-PNA; Egressy et al., 2023). These figures should be re-checked against the papers' tables before being quoted as exact.

### 3.3 Our contribution

We provide (1) a fair rule-versus-ML comparison scored on identical test rows with a single fixed review budget, (2) an order-safe, past-only feature set, and (3) a documented leakage finding (within-minute row order). We do **not** use graph features, so our absolute scores are not comparable to graph-based published results.

---

## 4. Data

### 4.1 Source and permissions

We use the *IBM Transactions for Anti-Money Laundering (AML)* dataset from Kaggle, file `HI-Small_Trans.csv`, generated by the simulator of Altman et al. (2023). The data is fully synthetic and publicly available, so it contains no real customer information. License terms: TODO (confirm on the Kaggle dataset page and state them here).

### 4.2 Observations, features and target

Each row is one transfer between two accounts. The target is `is_laundering` (1 if the transfer is part of a laundering pattern, 0 otherwise). Raw columns include timestamp, source and destination bank and account, amount received and paid, currencies, and payment format. We engineered 20 features in five groups:

- **Amount:** transaction amount and amount relative to the account's past average.
- **Currency:** currency of the transfer and whether paid and received currencies differ.
- **Payment format:** encoded payment type (for example ACH, cheque, credit card, wire).
- **Time:** day and time-of-day components, derived from timestamps that are only precise to the minute.
- **Account history (past-only):** previous transaction count, time since the account's last transaction, previous amount sum, and amount versus the account's past average.

The full list is in the appendix and in `src/features_rf.py`.

### 4.3 Sample sizes

| Split | Days | Rows |
|---|---|---|
| Train | 0-5 | 3,248,921 |
| Validation | 6-7 | 965,524 (1,036 laundering) |
| Test | 8-17 | 863,900 (1,611 laundering; 956 in days 8-9) |

The total is 5,078,345 rows with a laundering rate of about 0.1%. The split is defined once (`databricks/02_split.py`, `src/split.py`) and shared by the Spark and Python pipelines.

### 4.4 Cleaning and missingness

There are no missing values. Nine rows are duplicates and none is laundering, so they have no effect on conclusions. There are 591,212 self-transfers, of which only 11 are laundering. Timestamps are recorded only to the minute, which matters for the leakage issue described in Section 5.5. Details are in `results/full/eda_console_output.txt`.

### 4.5 Limitations and biases

The data comes from a generator, and its injected laundering patterns are cleaner and more regular than real laundering. Days 10-17 form a sparse tail of about 1,100 rows with roughly 58% laundering, which is not representative, so we report days 8-9 as the main test window and show all test days separately. We use a single dataset size (HI-Small), so we cannot say how results scale.

### 4.6 Sample data vs full data

All reported results come from the full 5.08M-row data. TODO: name the small sample file bundled in the repository for quick runs once it exists, and state which scripts accept it.

---

## 5. Methodology

### 5.1 Baseline: Spark rule engine

A rule baseline represents what many banks actually run. Our engine (`databricks/03_rules_engine.py`) applies nine rules, such as large amounts relative to history, unusual payment formats, and rapid repeat activity. Numeric thresholds are learned from **training rows only**. Rule weights are set by judgment and never fitted to labels, so the baseline cannot overfit the labels. Each transaction's `rule_score` is the sum of its rule flags. Many rows tie, so ties are broken randomly with seed 42 to avoid favoring any ordering.

### 5.2 Comparison models

- **Logistic Regression:** a simple linear, interpretable reference.
- **Random Forest:** a bagged tree ensemble that captures non-linear interactions with little tuning.
- **LightGBM:** gradient-boosted trees, typically the strongest model on tabular data.
- **Isolation Forest:** an unsupervised anomaly detector fit without labels, testing whether laundering is simply "unusual".

### 5.3 Preprocessing and features

Account-history features use strictly earlier rows only: previous count, time since last transaction, previous amount sum, and current amount versus the account's average. Shared code is in `src/features_rf.py`, so every model sees identical inputs.

### 5.4 Splitting and validation

We split by day: train on days 0-5, select models and hyperparameters on days 6-7, and evaluate on days 8-17. The test set is used once, at the end, for the final comparison. This prevents future information from reaching the model and prevents tuning on test data.

### 5.5 Leakage safeguards

- **Time split** instead of a random split.
- **Past-only features.** A leakage test rebuilds features using only days 0-7 and checks that they match the features computed on the full data.
- **Within-minute row-order artifact.** Because timestamps are only precise to the minute, we initially used the file's row order within a minute to build features. That order carried label signal and inflated validation PR-AUC from about 0.21 to about 0.45. We replaced those features with order-safe ones and added `assert_order_invariant`, which fails if shuffling rows within a minute changes any feature.
- **Rule thresholds from training rows only.**

Together these mean the headline numbers rely only on information available at scoring time.

### 5.6 Metrics

The main metric is **PR-AUC**. We also report ROC-AUC, recall@top 1%, precision@top 1% and precision@100. Higher is better for all of them. We never report accuracy. "Caught" means flagged in the top 1% by score and truly laundering. Metric code is in `src/metrics.py`.

### 5.7 Configuration and reproducibility

Random seeds are fixed (42 for tie-breaking). Library versions are pinned in `pyproject.toml` and `uv.lock`. The pipeline runs via `main.py` or the notebooks in `notebooks/`. Tuned parameters are saved in `models/tuned/`. TODO: add total run time.

---

## 6. Results

### 6.1 Validation leaderboard (model selection)

Split: validation, days 6-7, 1,036 laundering cases. Higher is better.

| Model | Variant | PR-AUC | ROC-AUC | Recall@1% | Precision@100 |
|---|---|---|---|---|---|
| LightGBM | baseline | 0.224 | 0.982 | 0.745 | 0.58 |
| LightGBM | tuned | 0.221 | 0.981 | 0.707 | 0.57 |
| Random Forest | tuned | 0.162 | 0.963 | 0.697 | 0.38 |
| Random Forest | baseline | 0.132 | 0.975 | 0.584 | 0.37 |
| Logistic Regression | tuned | 0.051 | 0.947 | 0.317 | 0.21 |
| Isolation Forest | tuned | 0.005 | 0.763 | 0.090 | 0.00 |

LightGBM leads on every ranking metric, with Random Forest second. Logistic Regression is far behind, so the signal is non-linear. Isolation Forest is near random, so laundering is not detectable as generic anomalies. Tuning did not help LightGBM (0.224 vs 0.221 PR-AUC), so we selected the untuned LightGBM as the final model. Artifacts: `results/validation_leaderboard.csv`, `results/figures/validation_leaderboard.png`, `results/*_val_metrics.json`.

![Validation leaderboard](results/figures/validation_leaderboard.png)

*Figure 1. Validation PR-AUC and recall@top 1% by model. Higher is better.*

### 6.2 Baseline vs best model (test set)

Split: test, days 8-9 (main view) and all test days (including the sparse tail). The test set was used once. Higher is better.

| View | Model | PR-AUC | ROC-AUC | Recall@1% | Precision@1% | Precision@100 |
|---|---|---|---|---|---|---|
| Days 8-9 | LightGBM | 0.093 | 0.974 | 0.565 | 0.063 | 0.26 |
| Days 8-9 | Spark rule engine | 0.001 | 0.470 | 0.007 | 0.001 | 0.00 |
| All days | LightGBM | 0.159 | 0.978 | 0.584 | 0.109 | 0.37 |
| All days | Spark rule engine | 0.002 | 0.444 | 0.006 | 0.001 | 0.00 |

On days 8-9, LightGBM catches 540 of 956 laundering cases in the top 1%, while the rules catch 7. That is a ratio of about 77x (540 / 7), well above the 2x bar. The rule engine's ROC-AUC is below 0.5, meaning its ranking is no better than chance on this data. Artifact: `results/final_comparison.csv`.

### 6.3 Review budget

| Budget | Reviewed | LightGBM caught (recall) | Rules caught (recall) |
|---|---|---|---|
| Top 0.5% | 4,313 | 409 (42.8%) | 4 (0.4%) |
| Top 1% | 8,627 | 540 (56.5%) | 7 (0.7%) |
| Top 2% | 17,255 | 669 (70.0%) | 17 (1.8%) |
| Top 5% | 43,139 | 803 (84.0%) | 32 (3.4%) |

Even at a 5% budget, the rules find fewer cases than LightGBM does at 0.5%. Artifact: `results/review_budget.csv`.

![Gains and PR curve](results/figures/test_gains_and_pr.png)

*Figure 2. Cumulative gains and precision-recall curve on test days 8-9. Higher is better.*

### 6.4 What the model learned

![Feature importance](results/figures/winner_feature_importance.png)

*Figure 3. LightGBM feature importance. Payment format ACH, time since last transaction, and amount are the largest.*

The model leans on payment format (especially ACH), how long an account has been idle, and the transaction amount. These are interactions between type, timing and size that a fixed threshold cannot express, which is consistent with the gap between LightGBM and the rules.

### 6.5 Confusion matrices (top 1% cut-off)

The cut-off flags the 8,627 highest-scored transactions on test days 8-9 (1% of rows). Positives = 956. Counts below are derived from the recall and review-budget figures; the true-negative count is approximate because it depends on the exact number of days 8-9 rows (about 862,700).

| Model | TP | FP | FN | TN (approx.) |
|---|---|---|---|---|
| LightGBM | 540 | 8,087 | 416 | 853,700 |
| Spark rule engine | 7 | 8,620 | 949 | 845,100 |

TODO: replace the approximate TN values with exact counts from the saved predictions.

### 6.6 Attempted changes, including failures

| Attempt | Outcome |
|---|---|
| LightGBM first config | Overfit (1-22 trees, PR-AUC 0.06); fixed with stronger regularisation |
| `scale_pos_weight` re-weighting | Hurt performance |
| Hyperparameter tuning, LightGBM | No meaningful gain over baseline (0.224 vs 0.221) |
| Within-minute row-order features | Looked great (val PR-AUC about 0.45) but was a leak; removed |
| Isolation Forest tuning | Still near random |

### 6.7 Saved artifacts and configurations

- Tuned parameters: `models/tuned/`
- Metrics JSON: `results/*_val_metrics.json`
- Tables: `results/*.csv`; figures: `results/figures/`
- Notebooks: `notebooks/*_impl.ipynb`, `notebooks/compare.ipynb`
- Spark: `databricks/`, dashboard PDF in `reports/`

---

## 7. Discussion

### 7.1 Answering the question

Yes. On the main test window (days 8-9), LightGBM's recall at the top 1% is 56.5% versus 0.7% for the rule engine, about 77 times as many cases caught, far beyond the 2x threshold. The conclusion holds on all test days too (58.4% vs 0.6%, about 97x).

### 7.2 Why the results look this way

The rules rely on fixed thresholds applied to weak signals, and about two thirds of laundering cases score 0 on every rule, so they cannot be ranked above ordinary traffic. LightGBM wins because it combines payment format, timing and amount in non-linear ways. Isolation Forest fails because it uses no labels and laundering is not unusual in isolation; individual laundering transfers look much like normal ones.

### 7.3 Errors and failures

LightGBM misses 44% of laundering at the top 1% (416 of 956 cases). Its precision there is only about 6%, so roughly 15 of every 16 flagged transactions are false alarms. Performance also fell from validation to test: recall@1% dropped from 74.5% to 56.5%, suggesting some drift between periods or an optimistic validation estimate.

### 7.4 Realism and comparison with published work

Our minority-class F1 is about 0.19 on days 8-9 and about 0.26 on all test days (best-threshold figures from the repository), well below the published roughly 0.63-0.68. The gap is expected because we use no graph features, and graph structure is where much of the signal in this benchmark lies. The data is also synthetic, so these numbers do not predict real-bank performance.

### 7.5 Tradeoffs and limitations

Larger review budgets raise recall but cost investigator time (1% is about 8,600 reviews in this window; 5% is about 43,000). Other limitations: a single dataset; only 956 positives on the main test window, so confidence intervals are wide (a bootstrap interval would quantify this); a deliberately simple rule baseline that a real bank might outperform; and tuning that changed little.

### 7.6 What the results do NOT establish

- They do not show that ML beats rules at a real bank, only on this synthetic data.
- They do not show that our model is competitive with graph-based methods; we did not test them.
- They do not prove the 2x result holds with a stronger, expert-built rule set.
- They do not show the exact 77x ratio is stable, since the rule engine's count (7) is very small.

### 7.7 Lessons and next steps

Lessons: hunt for leakage actively (the row-order artifact nearly produced a misleading result), use time splits, and treat minute-level timestamps carefully. Next steps: add graph features (distinct counterparties, fan-in/fan-out, cycles), build a stronger rule baseline, add bootstrap intervals, and test other dataset sizes.

---

## 8. Conclusion

On synthetic IBM HI-Small data, with a strict time split and order-safe features, LightGBM catches 540 of 956 laundering cases in the top 1% of test transactions versus 7 for a Spark rule engine, about 77 times more and well above the 2x target. The result is robust to our leakage checks, but it rests on synthetic data, omits graph features, and relies on a small positive count, so it should be read as evidence for ML ranking over simple rules, not as a prediction of production performance.

---

## 9. References

- Altman, E., Blanuša, J., von Niederhäusern, L., Egressy, B., Anghel, A., & Atasu, K. (2023). Realistic synthetic financial transactions for anti-money laundering models. *NeurIPS 2023 Datasets and Benchmarks*. arXiv:2306.16424. TODO: verify author list and venue.
- Egressy, B., et al. (2023). Provably powerful graph neural networks for directed multigraphs. arXiv:2306.11586. TODO: verify.
- IBM Transactions for Anti-Money Laundering (AML), Kaggle dataset. TODO: URL and access date.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR, 12*.
- Apache Spark / Databricks documentation. TODO: URLs and access dates.
- TODO: any tutorial or code you adapted.

---

## 10. Contributions and AI Assistance

### 10.1 Individual contributions

| Member | Contribution |
|---|---|
| TODO | Spark pipeline, rule engine, dashboard |
| TODO | Random Forest, LightGBM, Isolation Forest, comparison |
| TODO | Logistic Regression |

### 10.2 AI assistance disclosure

TODO: rewrite using the exact wording and format required in Section 5 of the assignment brief. Starting point:

- **Tool(s) used:** Claude Code (Anthropic). TODO: model/version.
- **What it was used for:** TODO (e.g., code generation and review of feature code and notebooks, debugging, explaining results, drafting this report).
- **What we did ourselves:** TODO.
- **How we verified AI output:** TODO (leakage tests, reproduction checks, re-running notebooks).
- **Anything we rejected or corrected:** TODO.

---

## Appendix

- Full hyperparameter grids: `models/tuned/`
- The nine rule definitions: `databricks/03_rules_engine.py`
- The 20 feature definitions: `src/features_rf.py`
- To reproduce: install dependencies from `uv.lock`, then run `main.py` or the notebooks in `notebooks/`.