<div align="center">

<img src="assets/hero_banner.png" alt="Nature's Decisions Banner" width="100%"/>

# Nature's Decisions
### *Interpretable Iris Classification — Powered by Decision Trees & Pruning*

[![Python](https://img.shields.io/badge/Python-3.10%2B-065F46?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Decision%20Tree-16A34A?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pruned Acc](https://img.shields.io/badge/Pruned%20Accuracy-96.67%25-B45309?style=for-the-badge)](#actual-results--pruning-experiments)
[![Interpretability](https://img.shields.io/badge/Model-White--Box%20Rules-065F46?style=for-the-badge)](#tree-structure--splitting-criteria)

*Turning flower measurements into transparent, auditable if-else rules — balancing Gini Impurity, Entropy, and `max_depth` pruning against overfitting.*

</div>

---

## Table of Contents

- [Project Overview & Objectives](#project-overview--objectives)
- [Tree Structure & Splitting Criteria](#tree-structure--splitting-criteria)
- [Dataset & Methodology](#dataset--methodology)
- [Actual Results & Pruning Experiments](#actual-results--pruning-experiments)
- [Installation & Execution](#installation--execution)
- [Key Findings, Limitations & Future Work](#key-findings-limitations--future-work)

---

## Project Overview & Objectives

Unlike distance-based or black-box models, a **Decision Tree** produces human-readable threshold rules that explain every single prediction. In [`notebooks/decision_tree_iris.ipynb`](notebooks/decision_tree_iris.ipynb), we:

1. Train an unconstrained Gini Decision Tree baseline and quantify how deep trees overfit training data.
2. Sweep `max_depth` from `1` to `10` to map the **underfitting → sweet spot → overfitting** curve.
3. Compare **Gini Impurity** vs. **Shannon Entropy** splitting criteria at the optimal depth (`max_depth = 3`).
4. Inspect the pruned tree diagram, Gini feature importances, and final confusion matrix.

---

## Tree Structure & Splitting Criteria

At each internal node, the tree picks the feature and threshold maximizing impurity reduction using either:

* **Gini Impurity:** $G(p) = 1 - \sum_{k=1}^{C} p_k^2$
* **Entropy:** $H(p) = -\sum_{k=1}^{C} p_k \log_2(p_k)$

```mermaid
flowchart TD
    R["Root Split: Petal Dimensions<br/>(All 120 Training Flowers)"] --> S["Iris Setosa Leaf<br/>(Pure Class Separation)"]
    R --> M["Depth 2 Split<br/>Versicolor vs. Virginica"]
    M --> V1["Depth 3 Leaves<br/>(Pruned at max_depth = 3)"]
    M --> V2["Depth >= 5 Unconstrained<br/>(100% Train, 93.33% Test — Overfit)"]

    style R fill:#065F46,color:#fff,stroke:#16A34A
    style S fill:#16A34A,color:#fff,stroke:#065F46
    style V1 fill:#B45309,color:#fff,stroke:#065F46
    style V2 fill:#DC2626,color:#fff,stroke:#065F46
```

---

## Dataset & Methodology

* **Dataset:** `sklearn.datasets.load_iris()` (`150` flowers, `4` morphological features, `3` balanced species).
* **Split:** Stratified **80/20** (`120` training / `30` test, `random_state = 42`). Note that Decision Trees are scale-invariant (monotonic threshold splits), so feature scaling is not required.

---

## Actual Results & Pruning Experiments

### Model Comparison Summary

| Model Configuration | Depth / Leaves | Train Accuracy | Test Accuracy | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Stump (`max_depth = 1`)** | 1 / 2 leaves | `0.6667` | `0.6667` | — |
| **Unconstrained Tree (`gini`)** | 5 / 8 leaves | `1.0000` | `0.9333` | `0.93` |
| **Pruned Tree (`max_depth = 3, gini`)** | **3 / 5 leaves** | **`0.9833`** | **`0.9667`** | **`0.97`** |
| **Pruned Tree (`max_depth = 3, entropy`)** | **3 / 5 leaves** | — | **`0.9667`** | — |

<div align="center">
  <img src="assets/max_depth_overfitting.png" alt="Decision Tree Max Depth Overfitting Curve" width="90%"/>
  <br/><sub><i>Figure 1: Training vs. Testing accuracy across <code>max_depth = 1..10</code> — test accuracy peaks at <code>max_depth = 3</code> (96.67%) before extra leaves memorize noise.</i></sub>
</div>

<br/>

<div align="center">
  <img src="assets/pruned_decision_tree.png" alt="Final Pruned Decision Tree" width="96%"/>
  <br/><sub><i>Figure 2: Complete white-box visualization of the final pruned tree (<code>max_depth = 3</code>, 5 leaf nodes).</i></sub>
</div>

<br/>

<div align="center">
  <img src="assets/tree_feature_importance_and_cm.png" alt="Feature Importance and Confusion Matrix" width="92%"/>
  <br/><sub><i>Figure 3: Final confusion matrix (29/30 correct) and Gini feature importances showing 100% reliance on petal geometry.</i></sub>
</div>

---

## Installation & Execution

```bash
git clone https://github.com/Hadjerkhaw/natures-decisions.git
cd natures-decisions
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/decision_tree_iris.ipynb
```

---

## Key Findings, Limitations & Future Work

* **Key Findings:** Pruning from 8 leaves down to 5 (`max_depth = 3`) simultaneously simplified the ruleset and boosted test accuracy from `93.33%` to **96.67%**. Both Gini and Entropy yielded identical accuracy (`96.67%`).
* **Limitations:** Single trees have high variance — slight changes to the training split can shift root thresholds, and axis-aligned splits cannot represent diagonal boundaries cleanly.
* **Future Improvements:** Apply cost-complexity pruning (`ccp_alpha`) with cross-validation and compare against ensemble bagging (Random Forest).
