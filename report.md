# Money Laundering Classification in Bank Transactions: Rule-Based Engine vs Machine Learning

EAS 510 Project 2 | Team: <names> | Date: <date>

> **How to use this template.** Replace every `TODO` and every *italic prompt* with your own
> text, then delete the prompts. Target length: 2,500-3,500 words. The "Facts you can use"
> boxes hold numbers already measured in this repo so you do not have to look them up;
> re-check each against the files linked next to it before you cite it.

---

## 1. Abstract (150-250 words)

*One paragraph. Cover, in order: the question; the data; the approach (rules vs ML, time split);
the main numbers (baseline vs best model, on the test set); the conclusion; one major limitation
(synthetic data, no graph features). Write this LAST. Count the words.*

TODO

---

## 2. Introduction

### 2.1 Problem and motivation
*Why money laundering detection matters; why investigators can only review a small share of
transactions; why rules alone are weak.*

TODO

### 2.2 Scope
*What is in scope (one dataset, five detectors, one fixed review budget). What is not (real bank
data, graph neural networks, deployment).*

TODO

### 2.3 Research question
*State it precisely.*

> If investigators can only review the top 1% of transactions, can our best ML model catch at
> least 2x more money laundering than a rule-based system?

TODO: add the hypothesis and what result would count as "yes" or "no".

---

## 3. Background and Related Work

### 3.1 Concepts
*Define in plain words: money laundering (placement, layering, integration), class imbalance,
PR-AUC, recall@top-k, why accuracy is misleading at a 0.1% base rate, time-based vs random
splits, data leakage.*

TODO

### 3.2 Prior approaches
*Rule-based AML systems (thresholds, structuring just under $10,000, velocity). Classical ML
(logistic regression, random forest, gradient boosting). Graph methods (fan-in/fan-out,
scatter-gather, cycles; graph neural networks). Cite each.*

> **Facts you can use**
> - Dataset and benchmark: Altman et al., NeurIPS 2023, arXiv 2306.16424.
> - Published minority-class F1 on HI-Small is about 63 (XGBoost with graph features) and about 68
>   (graph neural network, Multi-PNA; arXiv 2306.11586). Verify in the papers' tables before quoting.

TODO

### 3.3 Our contribution
*Distinguish it from the above: a fair rule-vs-ML comparison on identical test rows, an
order-safe past-only feature set, and a documented leakage finding. We do NOT use graph features.*

TODO

---

## 4. Data

### 4.1 Source and permissions
*IBM Transactions for Anti-Money Laundering (Kaggle), file `HI-Small_Trans.csv`. Synthetic data,
public, license terms: TODO (check the Kaggle page).*

TODO

### 4.2 Observations, features and target
*One row = one transfer. Target = `is_laundering`. List the raw columns and the 20 engineered
features (group them: amount, currency, payment format, time, account history).*

TODO

### 4.3 Sample sizes

> **Facts you can use** (source: `databricks/02_split.py`, `src/split.py`)
>
> | Split | Days | Rows |
> |---|---|---|
> | Train | 0-5 | 3,248,921 |
> | Validation | 6-7 | 965,524 (1,036 laundering) |
> | Test | 8-17 | 863,900 (1,611 laundering; 956 in days 8-9) |
>
> Total 5,078,345 rows; laundering rate about 0.1%.

TODO

### 4.4 Cleaning and missingness
*Missing values (0), duplicates (9 rows, none laundering), self-transfers (591,212, only 11
laundering), timestamps only to the minute. Source: `results/full/eda_console_output.txt`.*

TODO

### 4.5 Limitations and biases
*Synthetic generator; injected patterns are cleaner than real data; days 10-17 are a sparse tail
(about 1,100 rows, about 58% laundering) that we report separately; only one dataset size.*

TODO

### 4.6 Sample data vs full data
*State which files are bundled in the repo as a sample and which results come from the full
5.08M-row data. TODO: name the sample file once it exists.*

TODO

---

## 5. Methodology

### 5.1 Baseline: Spark rule engine
*Why a rule baseline; the 9 rules; thresholds learned on train rows only; weights set by
judgment, never fitted to labels; `rule_score` = sum of flags; ties broken randomly (seed 42).
Source: `databricks/03_rules_engine.py`.*

TODO

### 5.2 Comparison models
*Logistic Regression, Random Forest, LightGBM, Isolation Forest (unsupervised, fit without
labels). One sentence each on why it is included.*

TODO

### 5.3 Preprocessing and features
*Past-only features per account (previous count, time since last transaction, previous amount
sum, amount vs account average). Shared code: `src/features_rf.py`.*

TODO

### 5.4 Splitting and validation
*Day-based time split, one source of truth shared by Spark and Python. Hyperparameters chosen on
validation; test used once, at the end.*

TODO

### 5.5 Leakage safeguards
*Explain each safeguard and the evidence it works.*

- Time split instead of random split.
- Features use strictly earlier rows only; a leakage test rebuilds features from days 0-7 and
  compares.
- **Within-minute row-order artifact:** timestamps are only to the minute, and the file's row
  order inside a minute carried label signal. It inflated validation PR-AUC from about 0.21 to
  about 0.45. We replaced the features with order-safe ones and added `assert_order_invariant`.
- Rule thresholds from train rows only.

TODO

### 5.6 Metrics
*PR-AUC (main), ROC-AUC, recall@top 1%, precision@top 1%, precision@100. Higher is better for all.
Never accuracy. Explain what "caught" means (flagged in the top 1% AND truly laundering).
Source: `src/metrics.py`.*

TODO

### 5.7 Configuration and reproducibility
*Seeds, library versions (`pyproject.toml`, `uv.lock`), how to run (`main.py` or notebooks), run
time. Link the tuned-parameter files in `models/tuned/`.*

TODO

---

## 6. Results

*For every table and figure state: dataset/split, which days, and "higher is better" or "lower is
better". Link each saved artifact.*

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

TODO: interpret. Artifacts: `results/validation_leaderboard.csv`,
`results/figures/validation_leaderboard.png`, `results/*_val_metrics.json`.

![Validation leaderboard](results/figures/validation_leaderboard.png)

*Figure 1. Validation PR-AUC and recall@top 1% by model. Higher is better.*

### 6.2 Baseline vs best model (test set)

Split: test, days 8-9 (main) and all days (including the sparse tail). Test used once. Higher is
better.

| View | Model | PR-AUC | ROC-AUC | Recall@1% | Precision@1% | Precision@100 |
|---|---|---|---|---|---|---|
| Days 8-9 | LightGBM | 0.093 | 0.974 | 0.565 | 0.063 | 0.26 |
| Days 8-9 | Spark rule engine | 0.001 | 0.470 | 0.007 | 0.001 | 0.00 |
| All days | LightGBM | 0.159 | 0.978 | 0.584 | 0.109 | 0.37 |
| All days | Spark rule engine | 0.002 | 0.444 | 0.006 | 0.001 | 0.00 |

TODO: state the ratio (about 77x recall at top 1% on days 8-9: 540 vs 7 of 956) and answer the
2x question. Artifacts: `results/final_comparison.csv`.

### 6.3 Review budget

| Budget | Reviewed | LightGBM caught (recall) | Rules caught (recall) |
|---|---|---|---|
| Top 0.5% | 4,313 | 409 (42.8%) | 4 (0.4%) |
| Top 1% | 8,627 | 540 (56.5%) | 7 (0.7%) |
| Top 2% | 17,255 | 669 (70.0%) | 17 (1.8%) |
| Top 5% | 43,139 | 803 (84.0%) | 32 (3.4%) |

Artifact: `results/review_budget.csv`.

![Gains and PR curve](results/figures/test_gains_and_pr.png)

*Figure 2. Cumulative gains and precision-recall curve on test days 8-9. Higher is better.*

### 6.4 What the model learned

![Feature importance](results/figures/winner_feature_importance.png)

*Figure 3. LightGBM feature importance. Payment format ACH, time since last transaction, and
amount are the largest.*

TODO: one paragraph.

### 6.5 Confusion matrices (top 1% cut-off)

TODO: add a table for the rules and for LightGBM (TP, FP, FN, TN). Define the cut-off.

### 6.6 Attempted changes, including failures

*Be honest. These really happened; add what you measured.*

| Attempt | Outcome |
|---|---|
| LightGBM first config | Overfit (1-22 trees, PR-AUC 0.06); fixed with stronger regularisation |
| `scale_pos_weight` re-weighting | Hurt performance |
| Hyperparameter tuning, LightGBM | No meaningful gain over baseline (0.224 vs 0.221) |
| Within-minute row-order features | Looked great (val PR-AUC about 0.45) but was a leak; removed |
| Isolation Forest tuning | Still near random |
| TODO | TODO |

### 6.7 Saved artifacts and configurations

- Tuned parameters: `models/tuned/`
- Metrics JSON: `results/*_val_metrics.json`
- Tables: `results/*.csv`; figures: `results/figures/`
- Notebooks: `notebooks/*_impl.ipynb`, `notebooks/compare.ipynb`
- Spark: `databricks/`, dashboard PDF in `reports/`

---

## 7. Discussion

### 7.1 Answering the question
*Yes or no, with the numbers from 6.2. Say how far above the 2x bar.*

TODO

### 7.2 Why the results look this way
*Why the rules fail (fixed thresholds on weak signals; about two thirds of laundering cases score
0). Why LightGBM wins (payment format, timing and amount interactions). Why Isolation Forest fails
(no labels; laundering is not "unusual" in isolation).*

TODO

### 7.3 Errors and failures
*Missed cases (44% of laundering is not in the top 1%); false positives (precision about 6%);
validation-to-test drop (recall 74.5% to 56.5%).*

TODO

### 7.4 Realism and comparison with published work
*Our minority-class F1 (about 0.19 on days 8-9, about 0.26 on all test days) is well below the
published about 0.63-0.68, because we use no graph features. The data is synthetic, so these
numbers do not predict real-bank performance.*

TODO

### 7.5 Tradeoffs and limitations
*Review workload vs recall; single dataset; only 956 test positives so intervals are wide (add
a bootstrap interval if time allows); rule baseline is simple; tuning changed little.*

TODO

### 7.6 What the results do NOT establish
TODO

### 7.7 Lessons and next steps
*Lessons: leakage hunting, time splits, per-minute timestamps. Next: graph features (distinct
counterparties, fan-in/fan-out, cycles), a stronger rule baseline, other dataset sizes.*

TODO

---

## 8. Conclusion

*One short paragraph. Defensible findings only. No new results.*

TODO

---

## 9. References

*Pick one style (for example APA) and use it for every entry. Cite datasets, papers,
documentation and tutorials you adapted.*

- Altman, E., Blanuša, J., von Niederhäusern, L., Egressy, B., Anghel, A., & Atasu, K. (2023).
  Realistic synthetic financial transactions for anti-money laundering models. NeurIPS 2023
  Datasets and Benchmarks. arXiv:2306.16424. TODO: verify author list and venue.
- Egressy, B., et al. (2023). Provably powerful graph neural networks for directed multigraphs.
  arXiv:2306.11586. TODO: verify.
- IBM Transactions for Anti-Money Laundering (AML), Kaggle dataset. TODO: URL and access date.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. NeurIPS.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. JMLR 12.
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

*Use the exact disclosure wording and format required in Section 5 of the assignment brief.
Below is a starting point; make it accurate and specific.*

- Tool(s) used: Claude Code (Anthropic). TODO: model/version.
- What it was used for: TODO (for example code generation and review of feature code and
  notebooks, debugging, explaining results, drafting this template).
- What we did ourselves: TODO.
- How we verified AI output: TODO (leakage tests, reproduction checks, re-running notebooks).
- Anything we rejected or corrected: TODO.

---

## Appendix (optional)

*Supplements the main text; does not replace it. Ideas: full hyperparameter grids, the 9 rule
definitions, the 20 feature definitions, extra figures, how to reproduce.*

TODO
