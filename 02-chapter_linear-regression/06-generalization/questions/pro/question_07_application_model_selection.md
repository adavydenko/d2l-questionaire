# Question 7: Application - Model Selection Best Practices

## Question Details
- **Question Number:** 7
- **Type:** Short Answer
- **Difficulty Level:** Medium
- **Estimated Time:** 8 minutes

## Learning Objective
Test understanding of proper model selection procedures and the risks of improper evaluation practices.

## Question Text
You are working on a machine learning project to predict house prices. You have trained five different models (linear regression, polynomial regression, random forest, neural network, and gradient boosting) and need to select the best one.

**Scenario:** Your colleague suggests: "Let's test all five models on the test set and pick the one with the highest accuracy. Then we'll report that accuracy as our final model performance."

**Questions:**
1. **Identify the problem(s) with this approach.** (3 points)
2. **Describe the correct procedure for model selection and final evaluation.** (4 points)
3. **Explain why your recommended approach is better.** (3 points)

## Correct Answer

### 1. Problems with the colleague's approach (3 points):
- **Test set contamination:** Using the test set for model selection violates its purpose as an unbiased evaluation set
- **Optimistic bias:** The reported accuracy will be overly optimistic because you've selected the best performer on that specific test set
- **Overfitting to test data:** You're essentially treating the test set as a validation set, which compromises future generalization estimates

### 2. Correct procedure (4 points):
- **Step 1:** Split data into training, validation, and test sets (e.g., 60%/20%/20%)
- **Step 2:** Train all five models using only the training set
- **Step 3:** Evaluate all models on the validation set and select the best performer
- **Step 4:** Only after final model selection, evaluate the chosen model once on the test set
- **Step 5:** Report the test set performance as the final, unbiased estimate

### 3. Why this approach is better (3 points):
- **Unbiased evaluation:** Test set remains untouched during selection, providing reliable final performance estimate
- **Generalizable results:** The final reported accuracy better reflects real-world performance
- **Scientific rigor:** Follows established machine learning best practices and prevents data leakage

## Detailed Explanation
**The Fundamental Problem:**
The colleague's approach treats the test set as a "super-validation set," which defeats its purpose. Once you use test data for any decision-making (including model selection), it's no longer a true test of generalization.

**Real-world consequences:**
- Published results may not be reproducible
- Production deployment may show worse performance than expected
- Stakeholders may lose confidence in ML predictions

**Alternative for limited data:** If data is scarce, consider K-fold cross-validation for model selection instead of a single validation set.

## Related Concepts
- Data leakage and evaluation bias
- Cross-validation techniques
- Statistical significance testing
- Hyperparameter optimization

## Reference to Source Material
From d2l.ai Chapter: "Model selection should be done using a validation set, never the test set, to avoid overfitting the test data."