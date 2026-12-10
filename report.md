# Money Laundering Classification in Bank Transactions: Rule-Based Engine vs Machine Learning

EAS 510 Project 2 | Team: Sanju Revanth A R, Maithili Joshi, TODO (third member, if any) | December 2026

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