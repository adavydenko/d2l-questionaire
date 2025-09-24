# Question 9: Application

## Question Type: Practical Scenario
## Difficulty Level: Medium
## Learning Objective: Apply model selection principles with limited computational resources
## Estimated Time: 6 minutes

---

## Question:

As a machine learning engineer at a startup, you need to select the best model for a customer churn prediction task. You have limited computational budget and must choose between 5 different algorithms. Your dataset has 10,000 customers with a 15% churn rate.

**Available Models:**
- Logistic Regression
- Random Forest (100 trees)
- XGBoost
- Neural Network (2 hidden layers)
- SVM with RBF kernel

**Constraints:**
- Limited time: Can only perform 3-fold cross-validation
- Limited data: Cannot afford a separate test set
- Business requirement: Model must be explainable to stakeholders

**Design a model selection strategy that addresses these constraints and explain your reasoning.**

---

## Correct Answer:

## Recommended Model Selection Strategy:

### 1. Data Splitting Approach:
**Use Stratified 3-Fold Cross-Validation with Hold-out Test Set**

```
Total: 10,000 customers
├── Development Set: 8,000 customers (80%)
│   └── 3-fold CV: 5,333 train / 2,667 validation per fold
└── Final Test Set: 2,000 customers (20%)
```

**Rationale:**
- Stratified sampling maintains 15% churn rate in each fold
- 80-20 split provides reasonable training data while preserving test independence
- Despite "limited data" constraint, some test set is essential for unbiased evaluation

### 2. Model Evaluation Strategy:

**Phase 1: Cross-Validation Screening (Use Development Set)**

For each model, calculate:
- **Mean CV AUC-ROC** (suitable for imbalanced dataset)
- **Standard deviation** (stability measure)
- **Training time per fold**
- **Prediction time** (inference speed)

**Phase 2: Business Constraint Filtering**

Apply explainability filter:
- ✅ **Logistic Regression:** Highly explainable (feature coefficients)
- ✅ **Random Forest:** Moderately explainable (feature importance, tree visualization)
- 🔶 **XGBoost:** Moderately explainable (SHAP values, feature importance)
- ❌ **Neural Network:** Low explainability (black box)
- ❌ **SVM (RBF):** Low explainability (complex decision boundary)

**Phase 3: Final Selection**

From explainable models, select top 2 based on CV performance and evaluate on test set.

### 3. Expected Results Analysis:

**Likely Performance Ranking (for churn prediction):**
1. **XGBoost/Random Forest:** Best performance on tabular data
2. **Logistic Regression:** Good baseline, highly interpretable
3. **SVM:** Good but less interpretable
4. **Neural Network:** May overfit with limited data

**Recommended Final Selection:**
- **Primary choice:** XGBoost (if performance significantly better)
- **Alternative:** Logistic Regression (if performance close, prioritize interpretability)

### 4. Implementation Details:

**Cross-Validation Setup:**
```python
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
for model in models:
    cv_scores = cross_val_score(model, X_dev, y_dev, 
                               cv=skf, scoring='roc_auc')
    print(f"{model}: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
```

---

## Detailed Reasoning:

### Why This Strategy Works:

1. **Addresses Limited Data:** 3-fold CV maximizes training data utilization while providing reliable estimates

2. **Handles Class Imbalance:** Stratified sampling and AUC-ROC metric appropriate for 15% churn rate

3. **Respects Business Constraints:** Filters out non-explainable models early

4. **Computational Efficiency:** Only 3 folds × 5 models = 15 training runs

5. **Maintains Scientific Rigor:** Still reserves independent test set for final evaluation

### Risk Mitigation:

- **Small test set risk:** Mitigated by using CV for primary model selection
- **Limited CV folds:** Compensated by stratification and careful statistical analysis
- **Explainability trade-off:** Balanced with performance requirements

---

## Related Concepts:
- Stratified cross-validation
- Model selection under constraints
- Explainable AI
- Class imbalance handling
- Business-ML alignment

---

## Real-world Application:
This scenario reflects common startup constraints where perfect experimental design must be balanced with business realities, resource limitations, and stakeholder requirements. The approach prioritizes practical deployment success over theoretical optimality.
