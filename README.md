<div align="center">

# 💳 Credit Card Default Prediction

**Flag who's likely to miss next month's payment, tuned for the error that actually costs a bank money.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

<img src="assets/roc-comparison.png" alt="ROC curves: Decision Tree AUC 0.77 vs Logistic Regression 0.74" width="520">

</div>

---

## The problem

A card issuer wants to spot likely defaulters **before** the missed payment, so it can adjust credit lines, reach out or set reserves. The dataset is **30,000 clients** (UCI / Kaggle) with 6 months of bills, payments and repayment status. **22.1% defaulted.**

**Why recall matters most:** a missed defaulter costs an unpaid balance plus collections. A false alarm costs a quick manual review. So the model is chosen on **recall for the default class**, not raw accuracy.

## Approach

```mermaid
flowchart LR
    A["30,000 clients<br/>6 months of history"] --> B["Clean<br/>fold undocumented<br/>EDUCATION / MARRIAGE codes"]
    B --> C["Engineer 8 risk features<br/>utilization · max delay<br/>months late · pay ratio …"]
    C --> D["Stratified 80/20 split"]
    D --> E["Logistic Regression<br/>scaled · interpretable"]
    D --> F["Decision Tree<br/>GridSearchCV tuned"]
    E & F --> G["Compare recall · F1 · AUC<br/>+ precision-recall tradeoff"]
```

**Engineered features:** single-month snapshots are noisy, so I turned 18 raw monthly columns into features a credit analyst would recognize. They are `UTIL_1` (current utilization), `AVG_BILL_AMT`, `AVG_PAY_AMT`, `AVG_PAY_STATUS`, `MAX_DELAY` (worst delay in the window), `NUM_MONTHS_DELAYED`, `BILL_CHANGE` (balance trend) and `PAY_RATIO`.

## Results (held-out test set, 6,000 clients)

| Model | Accuracy | Precision | **Recall** | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.808 | 0.642 | 0.292 | 0.402 | 0.744 |
| **Decision Tree** ✅ | **0.820** | **0.651** | **0.398** | **0.494** | **0.767** |

- The Decision Tree catches **~36% more actual defaulters** than Logistic Regression (recall 0.40 vs 0.29) at slightly *higher* precision.
- **The feature engineering helped:** the same tuned tree scores ROC-AUC **0.754 on raw features only** and **0.767 with the engineered ones**.

<table>
<tr>
<td><img src="assets/feature-importance.png" alt="Top 10 feature importances, MAX_DELAY dominates" width="430"></td>
<td><img src="assets/precision-recall.png" alt="Precision-recall curves for both models" width="380"></td>
</tr>
<tr>
<td align="center"><code>MAX_DELAY</code> alone drives ~59% of the tree's decisions, and engineered features fill 4 of the top 6 spots</td>
<td align="center">The 0.5 threshold is a business choice. Lower it to catch more defaulters in exchange for more reviews</td>
</tr>
</table>

## Recommendation

Use the **Decision Tree as the primary model**: it has the best recall, and it works like an analyst's rule ("if repayment history is bad *and* utilization is high, flag it"). Keep **Logistic Regression alongside it** for cases that need a regulator-friendly, coefficient-level explanation. Set the decision threshold from the bank's real cost of a missed default versus a false alarm, not the default 0.5.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook credit_card_default_prediction.ipynb
```

Data: [UCI Default of Credit Card Clients](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) on Kaggle. Download `UCI_Credit_Card.csv` into the project root.

---

Part of my MMAI coursework at the Schulich School of Business. **Yousif Sarmad** · [LinkedIn](https://www.linkedin.com/in/yousif-sarmad-16794692) · [GitHub](https://github.com/YousifSarmad)
