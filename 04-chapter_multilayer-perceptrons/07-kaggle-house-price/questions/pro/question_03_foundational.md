# Question 3: Foundational - Model Evaluation Technique

## Question Details
- **Question Number**: 3
- **Question Type**: Fill-in-the-blank
- **Difficulty Level**: Easy
- **Learning Objective**: Explain the purpose and mechanics of k-fold cross-validation in model evaluation
- **Estimated Time**: 2 minutes

## Question Text
In k-fold cross-validation, the training set is divided into k equal parts. During each of the k rounds, _____ folds are used for training and _____ fold(s) are used for validation. This guarantees that each data point serves as validation data exactly _____ time(s).

## Answer
**Correct Answer**: k−1 folds for training, 1 fold for validation, exactly 1 time

## Explanation
In **k-fold cross-validation**:
- The training set is divided into k equal parts (folds)
- k models are trained in total; in each round, k−1 folds are used for training and the remaining 1 fold is held out for validation
- Because each fold acts as the validation set exactly once across the k rounds, every data point is used for validation exactly once

This approach provides:
1. **Robust evaluation**: Each data point serves as validation data exactly once, so the validation score is not sensitive to a single lucky or unlucky split
2. **Model ensembling**: Predictions from the k models can be averaged, which often reduces variance and improves generalization
3. **Reduced overfitting**: Multiple models trained on different data subsets are less likely to overfit to any one partition

## Related Concepts
- K-fold cross-validation
- Model ensembling
- Validation strategies
- Overfitting prevention