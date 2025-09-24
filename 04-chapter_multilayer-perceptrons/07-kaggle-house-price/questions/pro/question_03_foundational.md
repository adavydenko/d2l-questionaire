# Question 3: Foundational - Model Evaluation Technique

## Question Details
- **Question Number**: 3
- **Question Type**: Fill-in-the-blank
- **Difficulty Level**: Easy
- **Learning Objective**: Recall the cross-validation technique used in the chapter
- **Estimated Time**: 2 minutes

## Question Text
In the Kaggle house price prediction approach, the training dataset is split into _____ folds for cross-validation, and each model is trained for _____ epochs.

## Answer
**Correct Answer**: 5 folds, 10 epochs

## Explanation
The chapter implements **5-fold cross-validation** where:
- The training set is divided into 5 equal parts (folds)
- 5 models are trained, each using 4 folds for training and 1 fold for validation
- Each model trains for **10 epochs** (max_epochs=10)
- Final predictions are made by averaging the outputs of all 5 models

This approach provides:
1. **Robust evaluation**: Each data point serves as validation data exactly once
2. **Model ensembling**: Averaging predictions from multiple models often improves performance
3. **Reduced overfitting**: Multiple models trained on different data subsets are less likely to overfit

## Related Concepts
- K-fold cross-validation
- Model ensembling
- Training epochs
- Validation strategies
- Overfitting prevention