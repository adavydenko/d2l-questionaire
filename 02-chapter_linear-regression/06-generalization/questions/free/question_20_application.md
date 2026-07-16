# Question 20: Cross-Validation Application (Application)

**Question Type:** Short Answer Problem  
**Difficulty Level:** Medium  
**Learning Objective:** Apply knowledge of K-fold cross-validation to practical scenarios  
**Estimated Time:** 4 minutes

## Question:
A medical research team has only 100 patient records for training a disease prediction model. They're considering using 5-fold cross-validation for model selection.

**Part 1:** Describe how 5-fold cross-validation would work in this scenario. How many patients would be in each fold?

**Part 2:** What are the advantages of using cross-validation here compared to a simple train/validation split?

**Part 3:** Why might cross-validation be "very expensive to compute" as mentioned in the chapter exercises?

## Correct Answer:

**Part 1: 5-Fold Cross-Validation Process:**
- Divide 100 patients into 5 non-overlapping subsets of 20 patients each
- Train on 4 folds (80 patients), validate on 1 fold (20 patients)
- Repeat 5 times, each time using a different fold for validation
- Average the results across all 5 experiments

**Part 2: Advantages over Simple Split:**
- **Better use of limited data**: Every patient is used for both training and validation
- **More robust estimates**: Averaged results are less dependent on a particular train/test split
- **Reduced variance**: Multiple validation estimates provide better statistical reliability
- **Critical for small datasets**: With only 100 patients, holding out 20-30 for validation permanently would significantly reduce training data

**Part 3: Computational Expense:**
- **Multiple model training**: Must train the model K times (5 times in this case)
- **Increased time complexity**: 5x the computational cost compared to single train/validation split
- **Hyperparameter tuning**: If doing hyperparameter search, multiply the cost by the number of hyperparameter combinations
- **Resource intensive**: Particularly expensive for complex models or large datasets

## Related Concepts:
- Data scarcity
- Model validation
- Statistical reliability
- Computational complexity