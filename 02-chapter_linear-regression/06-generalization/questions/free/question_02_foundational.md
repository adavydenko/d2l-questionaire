# Question 2: Training Error vs Generalization Error

**Question Type:** Fill-in-the-blank  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of key error metrics
**Estimated Time:** 2-3 minutes

## Question:
Complete the following statements:

1. The _______ error is calculated on the training dataset and represents the model's performance on data it was trained on.

2. The _______ error is an expectation taken with respect to the underlying data distribution and represents expected performance on new, unseen data.

3. In practice, we estimate the generalization error using a separate _______ set.

## Correct Answers:
1. **Training** (or empirical)
2. **Generalization** 
3. **Test** (or validation)

## Detailed Explanation:
1. **Training error** (R_emp): A statistic calculated as the average loss over training examples. Formula: $R_{\text{emp}}[\mathbf{X},\mathbf{y},f] = \frac{1}{n}\sum_{i=1}^{n}l(\mathbf{x}^{(i)}, y^{(i)}, f(\mathbf{x}^{(i)}))$

2. **Generalization error** (R): The expected loss over the true data distribution. Formula: $R[p,f] = E_{(\mathbf{x},y)\sim P}[l(\mathbf{x},y,f(\mathbf{x}))]$

3. **Test set**: An independent dataset withheld from training, used to estimate how well the model generalizes to unseen data.

## Related Concepts:
- Empirical risk minimization
- Statistical learning theory
- Model evaluation metrics
- Data splitting strategies