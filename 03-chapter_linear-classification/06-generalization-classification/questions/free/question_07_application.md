# Question 7: Model Selection Strategy

**Type:** Scenario Analysis  
**Difficulty:** Medium  
**Learning Objective:** Design appropriate evaluation strategies to avoid test set contamination  
**Estimated Time:** 6 minutes

## Question
You are leading a machine learning project with these constraints:
- Limited dataset (10,000 labeled examples total)
- Need to compare 5 different architectures
- Each architecture has 3-4 hyperparameters to tune
- Must provide reliable performance estimates for publication
- Cannot collect additional data

Design a data splitting and evaluation strategy that addresses the test set reuse problems discussed in the chapter. Justify your approach.

## Correct Answer

**Recommended Strategy: Hierarchical Data Splitting**

**Split 1: Initial Division (70/15/15)**
- Training: 7,000 examples (70%)
- Validation: 1,500 examples (15%)
- Test: 1,500 examples (15%)

**Phase 1: Architecture Selection**
- Train all 5 architectures on training set with default hyperparameters
- Evaluate on validation set
- Select top 2-3 architectures based on validation performance
- This prevents contaminating test set with architecture selection

**Phase 2: Hyperparameter Tuning**
- For selected architectures, split training set further:
  - Train subset: 5,500 examples
  - Hyperparameter validation: 1,500 examples
- Use cross-validation within training subset if needed
- Tune hyperparameters using hyperparameter validation set

**Phase 3: Final Evaluation**
- Train best model(s) on full training set (7,000 examples)
- Evaluate ONCE on test set
- Report confidence intervals adjusted for multiple comparisons if evaluating multiple final models

**Additional Safeguards:**
- Document all model selection decisions before test evaluation
- Consider nested cross-validation if more robust estimates needed
- Use Bonferroni correction if reporting multiple final models
- Keep test set "sacred" - only touch it for final evaluation

**Justification:**
- Prevents adaptive overfitting by separating model selection from final evaluation
- Addresses multiple hypothesis testing through controlled comparison
- Maximizes training data while preserving evaluation integrity
- Provides publishable results with proper statistical interpretation

## Related Concepts
- Nested cross-validation
- Hold-out validation
- Multiple comparisons correction
- Hyperparameter optimization