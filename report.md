# Money Laundering Classification in Bank Transactions: Rule-Based Engine vs Machine Learning

EAS 510 Project 2 | Team: Sanju Revanth A R, Maithili Joshi | December 2026

---

## 1. Abstract

Investigators can only look at a small share of bank transactions. We asked one question: if they
can review only the top 1%, can our best machine learning model catch at least 2x more money
laundering than a rule-based system? We used the IBM HI-Small synthetic dataset (5.08M transfers,
about 0.1% laundering) and split it by time, not at random: train on days 0-5, choose models on days
6-7, and score the test days once. The baseline is a Spark rule engine with 9 hand-written rules. We
compared it with Logistic Regression, Random Forest, LightGBM and Isolation Forest, all on the same
past-only features. On test days 8-9, LightGBM caught 540 of 956 laundering cases in the top 1%
(recall 56.5%). The rule engine caught 7 (recall 0.7%). That is about 77x more, far above the 2x
bar, and a bootstrap interval puts the ratio between about 45x and 190x. Along the way we found a
leak: the row order inside a minute carried label signal and made validation PR-AUC look twice as
good (0.45 against 0.22). We removed it. The big limitation is that the data is synthetic and we
use no graph features, so our F1 (about 0.19) is far below published graph models (about 0.63-0.68).
These numbers do not predict how this would do in a real bank.

---

## 2. Introduction

### 2.1 Problem and motivation

Money laundering is moving illegal money through the financial system so it looks clean. Banks have
to watch for it, but there are millions of transactions and only a few hundred investigator hours.
So only a small share of transactions can ever be looked at by a person. The job of a detection
system is to put the suspicious ones at the top of the pile.

Rules are the usual first tool. A rule says "flag anything just under $10,000" or "flag more than
10 transfers in a day". Rules are easy to explain, but they are fixed and the launderers know them.
They also fire on a lot of normal activity. That is why we wanted to see how much a learned model
can add.

### 2.2 Scope

In scope: one dataset (IBM HI-Small), five detectors (the rule engine plus four ML models), and one
fixed review budget (the top 1% of transactions). Not in scope: real bank data, graph neural
networks, and deployment.

### 2.3 Research question

> If investigators can only review the top 1% of transactions, can our best ML model catch at
> least 2x more money laundering than a rule-based system?

**Hypothesis:** yes, because the rules only look at one transaction at a time with fixed thresholds,
and a model can combine weak signals (payment format, timing, amount, account history).

**What counts as yes:** on the test set, recall at the top 1% for the best ML model is at least 2x
the recall of the rule engine. If the ratio is below 2x, the answer is no.

---

## 3. Background and Related Work

### 3.1 Concepts

- **Money laundering** has three steps: placement (getting dirty money into the system),
  layering (moving it around to hide where it came from) and integration (bringing it back as
  clean money).
- **Class imbalance.** Only about 1 in 1,000 transactions here is laundering.
- **Accuracy is misleading.** A model that says "never laundering" is 99.9% accurate and catches
  nothing. So we never use accuracy.
- **PR-AUC** is the area under the precision-recall curve. It rewards ranking the rare laundering
  rows near the top. It is our main metric.
- **Recall@top 1%** is the share of all laundering that lands in the 1% highest-scored
  transactions. This matches the review budget in the question.
- **Time split vs random split.** A time split trains on the past and tests on the future, which
  is how a bank would use it. A random split lets the model see the future.
- **Data leakage** is when the model sees information it would not have in real use. It makes the
  scores look better than they really are.

### 3.2 Prior approaches

**Rule-based systems** are what most banks run today: threshold rules for large amounts,
structuring rules for amounts just under the $10,000 US reporting line, and velocity rules for many
transfers in a short time. **Classical ML** (logistic regression, random forest, gradient boosting)
learns the weights from labeled data instead of having people set them (Ke et al., 2017; Pedregosa
et al., 2011). **Graph methods** look at the network of accounts: fan-in, fan-out, scatter-gather
and cycles, and graph neural networks learn on that network directly (Egressy et al., 2023).

The dataset and benchmark come from Altman et al. (2023). On HI-Small they report a minority-class
F1 of about 63 for XGBoost with graph features, and Egressy et al. report about 68 for a graph
neural network (Multi-PNA). We have not re-checked these in the papers' tables for this report, so
treat them as approximate.

### 3.3 Our contribution

We do not try to beat the published numbers. We do three smaller things:

1. A fair rule-vs-ML comparison, on identical test rows, with the same metrics and the same
   review budget.
2. An order-safe, past-only feature set that Spark and Python build the same way.
3. A documented leakage finding (the within-minute row order, section 5.5).

We do **not** use graph features.

---

## 4. Data

### 4.1 Source and permissions

The data is *IBM Transactions for Anti-Money Laundering (AML)* on Kaggle, file `HI-Small_Trans.csv`
(Altman et al., 2023). It is synthetic and public, so there is no real customer data. We download it
with `ml/download_data.py` and it is git-ignored. The license and terms of use are on the
[dataset's Kaggle page](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml).

### 4.2 Observations, features and target

One row is one transfer between two accounts. The target is `is_laundering` (1 if the transfer is
part of a laundering pattern the generator injected).

Raw columns: timestamp, sender bank and account, receiver bank and account, amount received and
currency, amount paid and currency, payment format, and the label.

We build 20 features (`src/features_rf.py`):

| Group | Features |
|---|---|
| Amount | `log_amount_paid`, `amount_ratio` (received / paid), `is_round_100` |
| Currency | `ccy_mismatch` (paid and received currency differ) |
| Accounts | `is_self_transfer`, `cross_bank` |
| Payment format | seven 0/1 columns, one for each of ACH, Bitcoin, Cash, Cheque, Credit Card, Reinvestment, Wire |
| Time | `hour` |
| Account history (past only) | `from_prev_count`, `from_secs_since_last`, `to_prev_count`, `to_secs_since_last`, `from_prev_amt_sum`, `amt_vs_from_avg` |

The `day` column is never a feature.

### 4.3 Sample sizes

| Split | Days | Rows | Laundering |
|---|---|---|---|
| Train | 0-5 | 3,248,921 | about 2,500 |
| Validation | 6-7 | 965,524 | 1,036 |
| Test | 8-17 | 863,900 | 1,611 (956 in days 8-9) |

Total 5,078,345 rows. The laundering rate is about 0.1%. The split lives in
`databricks/02_split.py` and `src/split.py`, and the row counts match.

### 4.4 Cleaning and missingness

From `results/full/eda_console_output.txt`:

- No missing values.
- 9 duplicate rows (18 rows in duplicate groups), and none of them is laundering.
- No zero or negative amounts.
- 591,212 self-transfers (same account on both sides), and only 11 of them are laundering. Almost
  all Reinvestment rows are self-transfers.
- Currency mismatch (paid currency differs from received) is only 1.4% of rows.
- Timestamps are only to the minute, from 2022-09-01 00:00 to 2022-09-18 16:18. This matters for
  leakage (section 5.5).

### 4.5 Limitations and biases

- The data is made by a generator. The laundering patterns are injected, so they are cleaner and
  easier than real ones.
- Days 10-17 are a sparse tail (about 1,100 rows, about 58% laundering) that looks like a data
  artifact. A model scored on it would look better than it is, so we report days 8-9 as the main
  view and show all days separately.
- We only use the HI-Small size.

### 4.6 Sample data vs full data

All results in this report come from the **full 5.08M-row data**. The raw CSV and the Parquet export
are git-ignored (CI blocks CSV and Parquet files), so the repo does not hold a data sample. The
EDA outputs for the full data are in `results/full/`.

---

## 5. Methodology

### 5.1 Baseline: Spark rule engine

The baseline is a classic bank-style monitor, written in PySpark on Databricks
(`databricks/03_rules_engine.py`). We use it because it is what a bank would have without ML. It has
9 yes/no rules, and `rule_score` is the weighted sum of the flags:

| Rule | What it flags |
|---|---|
| `flag_large_amount` | Amount above the 99th percentile for its currency |
| `flag_near_threshold` | USD amount from 9,000 to 9,999.99 (structuring) |
| `flag_round_amount` | Amount is a multiple of 1,000 |
| `flag_currency_change` | Paid currency differs from received |
| `flag_cash_or_bitcoin` | Payment format is Cash or Bitcoin |
| `flag_high_velocity` | More than 10 transfers from one account in 24 hours |
| `flag_fan_out` | Unusually many different receivers in 24 hours |
| `flag_fan_in` | Unusually many different senders into one account in 24 hours |
| `flag_pass_through` | Account sends out 90-110% of what it received in the past 24 hours |

Three rules keep it fair. The rules never look at the label. Thresholds (the 99th percentiles)
are learned from **train rows only**. The weights are set by judgment, not fitted to the label,
because fitting them would turn the rules into a model. `rule_score` only takes values 0 to 9, so
there are a lot of ties at the cut-off. We break ties randomly with a fixed seed (42) that never
uses the label.

### 5.2 Comparison models

- **Logistic Regression**: the simplest learned model. It adds up weighted features. It shows
  what a linear model can do.
- **Random Forest**: many decision trees voting. It handles interactions between features without
  much tuning.
- **LightGBM**: gradient boosted trees. It is the usual strong choice for tabular data.
- **Isolation Forest**: unsupervised. It never sees the labels when it is fitted and only scores
  how unusual a row is. It tests whether laundering just looks "weird".

### 5.3 Preprocessing and features

All models use the same feature builder, `src/features_rf.py`. The account-history features use
only an account's **earlier** transactions: the previous count, the seconds since its last
transaction, the previous amount sum, and the current amount against the account's average. For
Logistic Regression we also shrink big values with a log and put every feature on the same scale;
the scaler learns from train only.

### 5.4 Splitting and validation

We split by day: train on days 0-5, validate on days 6-7, test on days 8-17. There is one source of
truth, saved once in Spark and matched exactly by `src/split.py`, so rules and ML are scored on the
same rows. Hyperparameters are picked on validation (a random search of 8-10 settings per model).
The test set is used once, at the end, in `notebooks/compare.ipynb`.

### 5.5 Leakage safeguards

- **Time split instead of random split.** The model never trains on the future.
- **Past-only features, with a test.** Each model notebook rebuilds the features from only the
  rows up to day 7 and compares them with the full-timeline features for the same rows. If any
  feature used a future row, the values would differ.
- **The within-minute row-order artifact.** This is the main thing we found. Timestamps are only to
  the minute, and up to about 11,000 rows can share one minute. The order of rows inside a minute
  in the file is an artifact of how it was written, and it carried label signal. Features built
  from that order pushed validation PR-AUC to about 0.45, twice the honest 0.22. We replaced them
  with features that only count strictly earlier minutes, and added `assert_order_invariant`, which
  shuffles the rows inside each minute and checks that every feature is unchanged.
- **Rule thresholds from train rows only.**
- **Test used once.** The winner is chosen on validation only. `compare.ipynb` first checks that
  it reproduces the recorded validation score before it touches test.

One honest caveat: LightGBM's early stopping and our setting selection both use the validation
window, so its validation score is slightly optimistic. The test set gives the honest number.

### 5.6 Metrics

All are higher-is-better, computed in `src/metrics.py`:

- **PR-AUC** (main), **ROC-AUC**
- **Recall@top 1%**: of all laundering, the share flagged in the 1% highest-scored rows
- **Precision@top 1%**: of the flagged rows, the share that are really laundering
- **Precision@100**: the same for the 100 highest-scored rows

"Caught" means a transaction is in the top 1% **and** is really laundering. We never use accuracy.

### 5.7 Configuration and reproducibility

- Python 3.11 or newer; libraries are pinned in `pyproject.toml` and `uv.lock`.
- Seeds: 42 for the rule tie-break. The bootstrap numbers in section 7.5 use seed 0.
- To reproduce: run the Databricks notebooks `01` to `04`, download the Parquet files into
  `data/export/`, run each `notebooks/*_impl.ipynb`, then run `notebooks/compare.ipynb`. The compare
  notebook takes about 30 seconds on a laptop; the model notebooks are the slow part.
- Tuned parameters are in `models/tuned/` (for example `random_forest_params.json`) and in the
  `tuned_params` block of each `results/*_val_metrics.json`. LightGBM's tuned settings were
  `num_leaves=31`, `min_child_samples=200`, `reg_lambda=1`, `colsample_bytree=0.8`,
  `n_estimators=215`.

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
| Logistic Regression | baseline | 0.047 | 0.943 | 0.266 | 0.31 |
| Isolation Forest | tuned | 0.005 | 0.763 | 0.090 | 0.00 |
| Isolation Forest | baseline | 0.003 | 0.785 | 0.021 | 0.00 |

LightGBM wins on validation, and tuning did not help it. Random Forest is second and tuning helped
it (PR-AUC 0.132 to 0.162). Logistic Regression is far behind, so a straight-line combination of
these features is not enough. Isolation Forest is close to random, as expected for a model that
never sees the labels. Note ROC-AUC is high for every supervised model (0.94 to 0.98) because there
are so many easy normal rows. That is why we pick on PR-AUC and recall at the top 1%.

Artifacts: `results/validation_leaderboard.csv`, `results/*_val_metrics.json`.

![Validation leaderboard](results/figures/validation_leaderboard.png)

*Figure 1. Validation PR-AUC and recall@top 1% by model (best variant of each). Higher is better.*

### 6.2 Baseline vs best model (test set)

Split: test, days 8-9 (main) and all days (including the sparse tail). Test was used once. Higher is
better. The ML model is the LightGBM baseline variant, since it won on validation.

| View | Model | PR-AUC | ROC-AUC | Recall@1% | Precision@1% | Precision@100 |
|---|---|---|---|---|---|---|
| Days 8-9 | LightGBM | 0.093 | 0.974 | 0.565 | 0.063 | 0.26 |
| Days 8-9 | Spark rule engine | 0.001 | 0.470 | 0.007 | 0.001 | 0.00 |
| All days | LightGBM | 0.159 | 0.978 | 0.584 | 0.109 | 0.37 |
| All days | Spark rule engine | 0.002 | 0.444 | 0.006 | 0.001 | 0.00 |

On days 8-9, the top 1% is 8,627 transactions. LightGBM catches 540 of the 956 laundering cases.
The rule engine catches 7. That is 540 / 7, about **77x** more. The bar was 2x, so the answer to the
research question is **yes**, and by a wide margin. The rules' ROC-AUC is 0.47, which is no better
than random ordering.

Artifact: `results/final_comparison.csv`.

### 6.3 Review budget

| Budget | Reviewed | LightGBM caught (recall) | Rules caught (recall) |
|---|---|---|---|
| Top 0.5% | 4,313 | 409 (42.8%) | 4 (0.4%) |
| Top 1% | 8,627 | 540 (56.5%) | 7 (0.7%) |
| Top 2% | 17,255 | 669 (70.0%) | 17 (1.8%) |
| Top 5% | 43,139 | 803 (84.0%) | 32 (3.4%) |

Test days 8-9, 956 laundering cases. Higher is better. Even if investigators could review five
times more (top 5%), the rules still catch less than the model does at 0.5%.

Artifact: `results/review_budget.csv`.

![Gains and PR curve](results/figures/test_gains_and_pr.png)

*Figure 2. Cumulative gains (left, log scale) and precision-recall curve (right) on test days 8-9.
Higher is better.*

### 6.4 What the model learned

![Feature importance](results/figures/winner_feature_importance.png)

*Figure 3. LightGBM feature importance (share of total gain, top 12). Higher means the model leaned
on it more.*

The biggest feature is payment format ACH (about 30% of the importance). Next is time since the
account's last transaction, for sender and receiver (about 26% together), then amount (about 11%) and
the sender's number of earlier transactions (about 10%). In plain words, the model learned that ACH
transfers, from accounts that have not moved money in a while or are brand new, are the ones to look
at. Every one of these is a signal that a single fixed threshold cannot express, which is part of
why the rules do so badly. The data is synthetic, so these patterns come from how IBM generated
laundering and may not exist in real data.

### 6.5 Confusion matrices (top 1% cut-off)

Test days 8-9, 862,792 rows. The cut-off is the 8,627 highest-scored rows (the top 1%). "Flagged"
means inside the cut-off.

**LightGBM**

| | Truly laundering | Not laundering |
|---|---|---|
| Flagged | 540 (TP) | 8,087 (FP) |
| Not flagged | 416 (FN) | 853,749 (TN) |

**Spark rule engine**

| | Truly laundering | Not laundering |
|---|---|---|
| Flagged | 7 (TP) | 8,620 (FP) |
| Not flagged | 949 (FN) | 853,216 (TN) |

Both systems flag the same number of rows, so the difference is only in which rows they pick. The
model's precision at this cut-off is 540 / 8,627 = 6.3%; the rules' is 0.08%.

### 6.6 Attempted changes, including failures

| Attempt | Outcome |
|---|---|
| LightGBM first config (63 leaves, `min_child_samples=50`, class weight about 36) | Overfit: validation PR-AUC peaked after 1-3 trees at about 0.06 and then got worse. Fixed with strong regularisation (few leaves, large `min_child_samples`, L2 penalty). |
| `scale_pos_weight` re-weighting | Hurt performance; the tuned LightGBM uses 1.0 |
| Hyperparameter tuning, LightGBM | No meaningful gain over baseline (0.224 vs 0.221) |
| Hyperparameter tuning, Random Forest | Helped: PR-AUC 0.132 to 0.162, recall@1% 0.584 to 0.697 |
| Hyperparameter tuning, Logistic Regression | Small gain: PR-AUC 0.047 to 0.051 |
| Within-minute row-order features | Looked great (validation PR-AUC about 0.45) but was a leak; removed |
| Isolation Forest tuning (including dropping the payment-format columns) | Still near random: PR-AUC 0.003 to 0.005 |
| Validation-to-test drop | LightGBM recall@1% fell from 74.5% (validation) to 56.5% (test days 8-9). Expected when predicting a later period, but we could not close it. |

### 6.7 Saved artifacts and configurations

- Tuned parameters: `models/tuned/`
- Metrics JSON: `results/*_val_metrics.json`
- Tables: `results/*.csv` (git-ignored because CI blocks CSVs; regenerate with `notebooks/compare.ipynb`)
- Figures: `results/figures/`; EDA figures and console output: `results/full/`
- Notebooks: `notebooks/*_impl.ipynb`, `notebooks/compare.ipynb`
- Spark: `databricks/`, and the dashboard PDF in `reports/`

---

## 7. Discussion

### 7.1 Answering the question

Yes. At a 1% review budget on test days 8-9, LightGBM catches 56.5% of laundering and the rule
engine catches 0.7%. The ratio is about 77x, which is far above the 2x bar. On all test days the
picture is the same (58.4% against 0.6%).

### 7.2 Why the results look this way

**Why the rules fail.** The rules use fixed thresholds on weak signals. Most of what they check
(round amounts, currency change, Cash or Bitcoin) also happens all the time in normal activity. On
test days 8-9, 70% of laundering cases score 0 on the rules, and only 63% of all rows do, so a
laundering row is actually *less* likely to be flagged than a normal row. That is why ROC-AUC is
0.47. Also, the patterns the generator injects (cycles, stacks, scatter-gather) span many accounts,
and our rules cannot see that.

**Why LightGBM wins.** It can combine payment format, timing and amount in ways a single threshold
cannot. Boosted trees also copes better than a linear model with features that matter only in
certain ranges, which is likely why Logistic Regression is so far behind.

**Why Isolation Forest fails.** It has no labels. Laundering here is not unusual on its own. It is
only unusual in combination (for example an ACH transfer between accounts that rarely talk), and
plenty of normal rows are unusual too.

### 7.3 Errors and failures

- **Missed cases.** 416 of 956 laundering cases (44%) are not in the top 1%. The model is a good
  ranker, but it still misses almost half.
- **False positives.** 8,087 of 8,627 flagged rows are normal. Precision is about 6%, so an
  investigator would work through roughly 16 flagged rows for each real case. That is much better
  than the rules (about 1 real case in 1,200) but still a heavy workload.
- **Validation to test.** Recall fell from 74.5% to 56.5%. Part of this is the validation score
  being slightly optimistic (section 5.5). Part is that laundering behaves differently on later
  days. We did not run a separate check to say how much is which.

### 7.4 Realism and comparison with published work

Our best minority-class F1 is about 0.19 on days 8-9 (about 0.26 on all test days). That is the
best F1 across all thresholds, not at the top-1% cut-off, where F1 is about 0.11. The published
results on this dataset are about 0.63-0.68. The gap is big, and the reason is that we use no graph
features: our model only sees each account's own history, while the published models see who is
connected to whom. The data is also synthetic. These numbers are a fair comparison between our rule
engine and our ML models. They do not predict real-bank performance.

### 7.5 Tradeoffs and limitations

- **Workload vs recall.** More review means more caught (top 5% gets 84%) but at a lower
  precision each time.
- **Few positives.** Only 956 test positives, so the numbers have some noise. We resampled the
  test rows 200 times (seed 0). LightGBM's recall at the top 1% has a 95% interval of about 53.4% to
  59.5%, the rules' is about 0.3% to 1.2%, and the ratio is about 45x to 190x. So even the low end is
  far above 2x. This was a one-off script and is not saved in the repo.
- **One dataset, one size.** We did not try the other IBM sizes.
- **The rule baseline is simple.** A bank's real system would be stronger than our 9 rules. A
  stronger baseline would narrow the gap, though we doubt it would bring it down to 2x.
- **Tuning changed little.** LightGBM's tuned version was no better than the baseline.

### 7.6 What the results do NOT establish

- That ML would beat the rules at a real bank. The data is synthetic.
- That LightGBM is better than every ML approach. We did not try graph features or neural nets, and
  published graph models do much better.
- That 56.5% recall would hold on future periods. It fell between validation and test already.
- Anything about the cost of false alarms, or whether investigators would trust the model.
- That the ranking of the four models would be the same on other data sizes.

### 7.7 Lessons and next steps

Lessons: a score that looks too good is the moment to go looking for a leak (the 0.45 turned out to
be 0.22). A time split matters. And timestamps to the minute are a trap when the file order inside
a minute is not random.

Next steps: add graph features (distinct counterparties, fan-in and fan-out, cycles), build a
stronger rule baseline, and try the other dataset sizes.

---

## 8. Conclusion

With a fixed review budget of the top 1% of transactions, our LightGBM model catches 56.5% of money
laundering on held-out test days (540 of 956), while a 9-rule Spark engine catches 0.7% (7 of 956).
That is about 77x more, far past the 2x bar we set, and the bootstrap interval stays well above it.
The rules rank about as well as random. We also found and removed a leak from row order inside a
minute, which had doubled the validation score. The results come from synthetic data and a model
with no graph features, so they show the method works on this benchmark and not how it would do in a
real bank.

---

## 9. References

Altman, E., Blanuša, J., von Niederhäusern, L., Egressy, B., Anghel, A., & Atasu, K. (2023).
Realistic synthetic financial transactions for anti-money laundering models. *Advances in Neural
Information Processing Systems (NeurIPS 2023), Datasets and Benchmarks Track*. arXiv:2306.16424.
https://arxiv.org/abs/2306.16424

Egressy, B., von Niederhäusern, L., Blanuša, J., Altman, E., Wattenhofer, R., & Atasu, K. (2023).
Provably powerful graph neural networks for directed multigraphs. arXiv:2306.11586.
https://arxiv.org/abs/2306.11586

IBM. (n.d.). *IBM transactions for anti-money laundering (AML)* [Data set]. Kaggle.
https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
(accessed December 10, 2026)

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A
highly efficient gradient boosting decision tree. *Advances in Neural Information Processing
Systems, 30*.

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine
Learning Research, 12*, 2825-2830.

Databricks. (2026). *Rule engine baseline dashboard* [Published dashboard, Databricks workspace; access
may require workspace permission, a PDF copy is in `reports/`].
https://dbc-d3eb941a-e954.cloud.databricks.com/dashboardsv3/01f1e3e27b141734bc19c5b4e279a62b/published?o=7474655710448676
(accessed December 10, 2026)

---

## 10. Contributions and AI Assistance

### 10.1 Individual contributions

Based on the git history.

| Member | Contribution |
|---|---|
| Sanju Revanth A R | Spark pipeline, rule engine, dashboard; Random Forest, LightGBM, Isolation Forest |
| Maithili Joshi | Data loader, EDA and cleaning; Logistic Regression; model comparison |

### 10.2 AI assistance disclosure

- **Tool(s) used:** Claude Code (Anthropic). Finishing this report and the final checks used
  Claude Sonnet 5.5.
- **What it was used for:** code and notebook review, debugging, regenerating the comparison
  figures, computing the confusion matrices and bootstrap intervals in this report, and drafting
  this report.
- **What we did ourselves:** we chose the question and the approach, built and ran the Spark
  pipeline and the model notebooks, and reviewed and edited the report.
- **How we verified AI output:** the leakage tests, the order-invariance check, the check that
  `compare.ipynb` reproduces the validation score, re-running the notebooks, and checking every
  number in the report against the files in `results/`.
- **Anything we rejected or corrected:** we checked the template's F1 figures against our own
  runs. They are best-threshold F1, not F1 at the top-1% cut-off, so section 7.4 says both.

---

## Appendix: How to reproduce

1. Download the data: `uv run python ml/download_data.py`.
2. Run the Databricks notebooks `01_ingest`, `02_split`, `03_rules_engine`, `04_export` in order.
   Download the export into `data/export/`.
3. Run `notebooks/random_forest_impl.ipynb`, `lightgbm_impl.ipynb`, `isolation_forest_impl.ipynb`
   and `logistic_regression_impl.ipynb`. Restart the kernel after any change in `src/`.
4. Run `notebooks/compare.ipynb`. It writes the CSV tables and the figures.

The 9 rule definitions are in section 5.1 and the 20 features are in section 4.2.
