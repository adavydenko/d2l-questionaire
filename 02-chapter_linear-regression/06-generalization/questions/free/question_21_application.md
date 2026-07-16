# Question 21: Dataset Size Impact Analysis (Application)

**Question Type:** Scenario Analysis  
**Difficulty Level:** Medium  
**Learning Objective:** Analyze the relationship between dataset size, model complexity, and generalization  
**Estimated Time:** 6 minutes

## Question:
A startup is developing an image classification model for a specialized medical application. They have the following scenarios:

**Scenario A:** 500 medical images, considering a simple linear classifier
**Scenario B:** 500 medical images, considering a deep neural network with 10 million parameters
**Scenario C:** 50,000 medical images, considering the same deep neural network
**Scenario D:** 50,000 medical images, considering the simple linear classifier

Rank these scenarios from **most likely to least likely to suffer from overfitting**. For this question, "overfitting risk" means the risk that training error is significantly lower than test error (i.e., poor generalization due to excess model capacity relative to data). A scenario where the model is too simple to fit the data (underfitting) has *low* overfitting risk and should be ranked toward the bottom, regardless of whether it would generalize well in practice. Justify your ranking using principles from the chapter.

## Correct Answer:

**Ranking (Most to Least Likely to Overfit):**

1. **Scenario B** (500 images + 10M parameter DNN) - HIGHEST overfitting risk
2. **Scenario A** (500 images + linear classifier) - MODERATE overfitting risk  
3. **Scenario D** (50,000 images + linear classifier) - LOW overfitting risk
4. **Scenario C** (50,000 images + 10M parameter DNN) - LOWEST overfitting risk

**Justification:**

**Scenario B (Highest Risk):**
- Extreme mismatch: 10 million parameters with only 500 training examples
- Ratio of parameters to data is ~20,000:1
- Deep network can easily memorize all 500 examples
- Classic case of insufficient data for model complexity

**Scenario A (Moderate Risk):**
- Simple model with limited data
- Linear classifier has fewer parameters, less prone to memorization
- Still risky due to small dataset size
- May actually suffer from underfitting instead

**Scenario D (Low Risk):**
- Large dataset (50,000) with simple model
- Good data-to-parameter ratio
- Linear model unlikely to overfit with abundant data
- May underfit if problem requires more complex relationships

**Scenario C (Lowest Risk):**
- Optimal balance: complex model with sufficient data
- 50,000 images can support deep learning
- As chapter states: "deep learning only outperforms linear models when many thousands of training examples are available"
- Modern deep learning success depends on large datasets

**Key Principles Applied:**
- "More complex models often require more data"
- "More data almost always leads to better generalization"
- "Fixing our model, the fewer samples we have... the more likely we are to encounter overfitting"

## Related Concepts:
- Parameter-to-data ratio
- Deep learning data requirements
- Model capacity vs. data availability