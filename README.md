# Credit Card Default Risk: A Complete and Interpretable Machine-Learning Workflow

*Predicting which credit-card customers will miss their next payment, with standard scikit-learn tools: pipelines, dimensionality reduction (PCA), tuned logistic regression / random forest / gradient boosting, bank-style metrics, a cost-based decision threshold and model explanation.*

**Author:** Naghme Salavatinejad, PhD (Mathematics Education) · salavatinejadn@gmail.com · [LinkedIn](https://www.linkedin.com/in/naghme-salavatinejad)

---

## In plain words (no machine-learning background needed)

A bank gives credit cards to thousands of customers. Some of them will fail to pay next month's bill (a **default**). If the bank could estimate each customer's **probability of default**, it could monitor risky accounts earlier, offer help, and set credit limits more carefully.

This project builds that estimate from 30,000 real customer records and shows the full workflow a bank's risk team would follow: check the data, create meaningful variables, train and tune several well-known models, judge them with bank metrics, turn probabilities into **decisions** using costs, and explain what drives the risk.

**What this project demonstrates**
- clean, leak-free modelling with **pipelines** and **cross-validation**;
- **dimensionality reduction** (PCA) used and tested honestly, not just applied;
- tuning of three widely used models and an honest comparison, including a **bootstrap** check;
- **credit-risk vocabulary** (AUC, Gini, KS, calibration) and a **cost-based threshold**;
- interpretation (odds ratios, permutation importance) and a clear list of limitations.

## At a glance

| | |
|---|---|
| **Data** | UCI *Default of Credit Card Clients*: 30,000 customers of a bank in Taiwan, 23 variables (April to September 2005); 22.1% defaulted in the following month |
| **Models** | Logistic regression · Random forest · Gradient boosting, each tuned with 5-fold cross-validation |
| **Test AUC** | Gradient boosting **0.780** · Random forest **0.777** · Logistic regression 0.741 |
| **Cost-based decision** | Threshold 0.17: catches **73%** of defaulters (flagging 43% of customers); expected cost per customer **0.57** vs 1.11 when approving everyone |
| **Main message** | Repayment history dominates the risk; flexible models rank customers clearly better than logistic regression (+0.036 AUC, 95% interval [0.026, 0.046]); and the decision threshold, which depends on costs, matters as much as the model |

---

## 1. The problem

Predict, for each customer, whether they will default next month, using their credit limit, basic profile, repayment history, bills and payments. About one customer in five defaults, so the classes are **imbalanced**, and the two possible mistakes have **different costs**:

- *missing a defaulter* (the bank loses money), and
- *wrongly flagging a good customer* (the bank annoys a customer or loses business).

## 2. Data

**Source:** [UCI Machine Learning Repository, Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (Yeh, 2009; licence CC BY 4.0). **The raw file is not included in this repository.**

| Variable group | Meaning |
|---|---|
| `LIMIT_BAL` | Credit limit |
| `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | Customer profile (`SEX` and `MARRIAGE` are **not** used by default, see section 7) |
| `PAY_1` … `PAY_6` | Repayment status in each of the last six months: −2 = no consumption, −1 = paid in full, 0 = revolving credit, 1, 2, … = months of delay |
| `BILL_AMT1` … `BILL_AMT6` | Bill amounts of the last six months |
| `PAY_AMT1` … `PAY_AMT6` | Amounts paid in the last six months |
| `default` | **Target**: default in the next month |

**Data checks.** There are no missing values, and 35 rows are identical to another row (kept, because they may be different customers). The documentation defines `EDUCATION` values 1 to 4 and `MARRIAGE` values 1 to 3 only, but the file also contains `EDUCATION` codes 0, 5 and 6 (345 customers) and `MARRIAGE` code 0 (54 customers). They are merged into the "others" category, and the counts before and after are printed in the notebook.

**New variables created (feature engineering)**

| Variable | Meaning |
|---|---|
| `n_late` | In how many of the last six months was the customer late? |
| `max_delay` | The longest delay (in months) |
| `util_ratio` | Last bill divided by the credit limit |
| `pay_ratio` | Total paid divided by total billed (capped at 5) |

![Data overview](figures/01_data_overview.png)

*Left: about 22% of customers default. Middle: the default rate rises sharply once the last payment is late. Right: the six monthly bill amounts are strongly correlated.*

## 3. Method, step by step

1. **Split.** 80% of the customers (24,000) for training and tuning, 20% (6,000) for a **test set used only once** at the end (stratified, so both parts have the same default rate).
2. **Pipeline.** Scaling, category encoding and PCA are chained with the model. They are learned only from the training part of each cross-validation fold, so no information leaks from validation or test data.
3. **Dimensionality reduction (PCA).** The six monthly bill amounts are almost copies of each other. PCA replaces them by a few components. The notebook shows how many components keep 95% of the variation and compares the cross-validated AUC of a logistic regression **with and without** PCA. PCA is kept only if it does not cost accuracy.
4. **Models and tuning.** Logistic regression (tuned regularisation), random forest (tree depth, leaf size) and gradient boosting (learning rate, depth, rounds, regularisation). Classes are **not** re-weighted, so predicted probabilities stay meaningful.
5. **Model choice.** The best model is chosen by **cross-validation on the training part**, not on the test set.
6. **Evaluation.** AUC, Gini, KS, PR-AUC, Brier score, ROC and calibration curves, plus a **paired bootstrap** (500 resamples) for the AUC difference between the best model and logistic regression.
7. **Decision threshold.** A cost-based rule: missing a defaulter is assumed to cost five times more than wrongly flagging a good customer. The threshold that minimises expected cost is chosen on out-of-fold training predictions and then evaluated on the test set.
8. **Explanation.** Odds ratios from the logistic regression and permutation importance for the best model.

## 4. How the models are judged

| Metric | What it tells you |
|---|---|
| **AUC** | Probability that a random defaulter gets a higher risk score than a random non-defaulter (0.5 = chance, 1 = perfect) |
| **Gini** | 2 × AUC − 1, the same information on a 0-to-1 scale used in credit scoring |
| **KS** | Largest gap between the score distributions of defaulters and non-defaulters |
| **PR-AUC** | How well defaulters are ranked at the top; the baseline is the default rate (0.22) |
| **Brier score** | Average squared error of the probabilities (lower is better) |
| **Calibration** | Do customers given a 30% risk really default about 30% of the time? |
| **Cost per customer** | Expected cost of the decision rule under the cost assumption |

## 5. Results

### 5.1 Did dimensionality reduction help?

Two principal components keep at least 95% of the variation of the six bill amounts. The cross-validated AUC of a logistic regression is **0.7566 with PCA and 0.7570 without**, so PCA gives a simpler model at no cost in accuracy, and it was used in the final pipelines.

![PCA on the six bill amounts](figures/02_pca_bill_amounts.png)

### 5.2 Model comparison

**Tuning (5-fold cross-validation on the training part, AUC)**

| Model | CV AUC | Chosen settings |
|---|---|---|
| Random forest | **0.7868** | no depth limit, at least 20 customers per leaf |
| Gradient boosting | 0.7858 | learning rate 0.05, depth 6, 15 leaves, 200 rounds, L2 penalty 10 |
| Logistic regression | 0.7566 | regularisation C = 10 |

**Test set (6,000 customers)**

| Model | AUC | Gini | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| Gradient boosting | **0.7799** | **0.560** | **0.426** | **0.558** | **0.1347** |
| Random forest | 0.7767 | 0.553 | 0.425 | 0.555 | 0.1354 |
| Logistic regression | 0.7408 | 0.482 | 0.391 | 0.503 | 0.1428 |
| No model (same risk for all) | 0.5000 | 0.000 | 0.000 | 0.221 | 0.1723 |

The random forest was selected by cross-validation (as it should be, because the test set must not drive decisions). On the test set gradient boosting is marginally higher: the two ensembles are **practically tied**.

**Is the improvement over logistic regression real?** The paired bootstrap gives a random-forest advantage of **+0.036 AUC, 95% interval [0.026, 0.046]**. The interval excludes zero, so the gain is unlikely to be chance.

![ROC and calibration](figures/03_roc_and_calibration.png)

*Left: the two ensembles are clearly above logistic regression. Right: the predicted probabilities of all three models are close to the observed default rates (good calibration).*

### 5.3 From probabilities to decisions

With the assumption that a missed defaulter costs five times as much as a wrongly flagged good customer, the cost-optimal threshold is **0.17**, far below the usual 0.5.

![Cost of decisions](figures/04_cost_threshold.png)

| Policy | Threshold | Customers flagged | Defaulters caught | Flagged who default | Cost per customer |
|---|---|---|---|---|---|
| Approve everyone (no model) | – | 0% | 0% | – | 1.106 |
| Model, threshold 0.5 | 0.50 | 12.2% | 36.2% | 65.9% | 0.746 |
| Model, cost-optimal threshold | 0.17 | 43.4% | 73.2% | 37.4% | **0.567** |

The cost-optimal rule halves the expected cost compared with approving everyone. The price is a lower precision: many flagged customers do not default, which is acceptable only because a missed defaulter is assumed to be much more expensive.

### 5.4 What drives the risk?

Customers late in none of the last six months defaulted 11.7% of the time; those late in all six defaulted **70.3%** of the time.

| Months late (`n_late`) | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Customers | 19,931 | 4,426 | 1,899 | 1,154 | 951 | 298 | 1,341 |
| Default rate | 11.7% | 29.8% | 38.8% | 50.9% | 57.3% | 57.4% | 70.3% |

![Permutation importance](figures/06_permutation_importance.png)

*Permutation importance of the random forest: shuffling last month's repayment status (`PAY_1`) lowers the AUC by about 0.035, about four times more than the next variables (credit use `util_ratio`, `n_late`, `max_delay`, `LIMIT_BAL`).*

![Odds ratios](figures/05_odds_ratios.png)

*Logistic regression, odds ratios per standard deviation: one more standard deviation of `n_late` multiplies the odds of default by 2.2, of `max_delay` by 1.3 and of `PAY_1` by 1.25; a higher credit limit lowers the odds (0.79). Coefficients of strongly related inputs (for example the negative one for `PAY_2`) should not be interpreted one by one, and the "others" education group is small (468 customers).*

## 6. What I take from this

1. **Past repayment behaviour is by far the best signal of future default.** Simple summaries such as the number of late months already separate customers well.
2. **Flexible models add real value here**, about 0.04 AUC over logistic regression, but the two ensemble models are indistinguishable, and logistic regression remains a useful transparent baseline.
3. **Dimensionality reduction was worth it for simplicity, not for accuracy:** two components replace six nearly identical columns without losing performance. With only 25 inputs, large accuracy gains were not expected.
4. **Models need a decision rule.** The same model catches 36% or 73% of defaulters depending on the threshold, and the right threshold depends on the costs of the two errors, which must come from the business.
5. **Probabilities can be trusted** when classes are not artificially re-weighted, which makes the cost-based rule meaningful.

## 7. Limitations and responsible use

- **Old, single-market data** (Taiwan, 2005); patterns may differ elsewhere and today.
- **One random split.** A real bank would also validate on a later time period.
- **The cost ratio (5 to 1) is an assumption.** Another ratio gives another threshold; the method is the point.
- **Selection bias.** Only customers who received a card are observed.
- **Sensitive attributes.** Gender and marital status are not used as inputs by default (`USE_SEX_MARRIAGE = False`), because decisions based on them are restricted in many countries. Age and education are still used and would need a fairness and legal review in practice.
- **Prediction is not explanation.** Importance and odds ratios describe patterns, not causes.
- This is a learning project on public data. It is not a production credit model and contains no monitoring or governance.

## 8. How to run it

**Requirements:** Python 3.9 or newer and the packages in `requirements.txt`.

```bash
pip install -r requirements.txt
jupyter notebook credit_default_risk.ipynb
```

1. **Data:** the notebook looks for a file in a folder named `data/` (the UCI Excel or a csv copy). If the folder has no file, it downloads the dataset automatically with the `ucimlrepo` package (internet needed) and saves a copy in `data/`. You can also download it manually from the UCI page above.
2. Choose **Kernel → Restart & Run All**. The notebook runs in a few minutes on a laptop CPU.
3. Settings (random seed 42, test share, number of tuning trials, cost ratio, use of sensitive attributes) are at the top of the notebook. Results can differ very slightly across library versions.

**Repository structure**

```
.
├── credit_default_risk.ipynb   # Full workflow with explanations and outputs
├── README.md
├── requirements.txt
├── figures/                    # Figures used in this README (produced by the notebook)
└── data/                       # Created when you run the notebook (not tracked)
```

## Glossary

<details>
<summary>Click to open</summary>

- **Default:** failing to pay the next bill.
- **Pipeline:** a chain of preprocessing steps and a model that is fitted as one unit, which prevents data leakage.
- **PCA (principal component analysis):** replaces correlated columns by a few new columns that keep most of the information.
- **Cross-validation:** splitting the training data into parts, training on some and checking on the others, to tune settings fairly.
- **Hyperparameter:** a setting chosen before training (for example tree depth).
- **Calibration:** whether predicted probabilities match observed frequencies.
- **Threshold:** the probability above which a customer is flagged as high risk.
- **Odds ratio:** how many times the odds of default are multiplied when a variable rises by one standard deviation.
- **Permutation importance:** the drop in accuracy when one input is shuffled.
- **Bootstrap:** resampling the test data many times to see how much a result varies by chance.

</details>

## References

Yeh, I.-C. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications, 36*(2), 2473–2480.
