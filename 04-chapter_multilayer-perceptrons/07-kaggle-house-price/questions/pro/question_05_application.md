# Question 5: Application - Model Selection Scenario

## Question Details
- **Question Number**: 5
- **Question Type**: Scenario-based Multiple Choice
- **Difficulty Level**: Medium
- **Learning Objective**: Apply cross-validation concepts to select appropriate model evaluation strategy
- **Estimated Time**: 6 minutes

## Question Text
You're working on a house price prediction project with 1200 training examples. You have three different model architectures to compare:
- Model A: Linear regression (like the chapter baseline)
- Model B: 2-layer neural network
- Model C: 3-layer neural network with dropout

Given the limited dataset size, which evaluation strategy would be most appropriate for selecting the best model?

A) Train each model on 80% of data, test on 20%, select the model with lowest test error
B) Use 10-fold cross-validation, compare average validation scores
C) Use 5-fold cross-validation, compare average validation scores
D) Train all models on full dataset, select based on training error

## Answer
**Correct Answer**: C) Use 5-fold cross-validation, compare average validation scores

## Explanation

**Why C is correct:**
- **Optimal for dataset size**: With 1200 examples, 5-fold CV provides good balance between training data per fold (960 examples) and validation data (240 examples)
- **Robust evaluation**: Each model gets evaluated 5 times on different data splits
- **Prevents overfitting assessment**: Using average validation scores prevents selecting a model that just got lucky on one particular train/test split
- **Consistent with chapter approach**: Matches the methodology used in the Kaggle house price example

**Why other options are wrong:**
- A) Single train/test split is unreliable - results can vary significantly based on random split
- B) 10-fold CV leaves only 120 examples per validation fold and 1,080 for training per fold; while technically valid, it is more computationally expensive (twice as many folds) and provides no meaningful accuracy advantage over 5-fold CV at this dataset size. 5-fold CV is the standard recommended for datasets in the low-thousands range and matches the chapter methodology directly
- D) Training error is useless for model selection - more complex models will always have lower training error

**Additional considerations:**
- For final model, train on entire dataset using hyperparameters selected via CV
- Consider ensemble of top-performing models
- Monitor both bias (underfitting) and variance (overfitting)

## Related Concepts
- Cross-validation strategies
- Model selection vs model assessment
- Bias-variance tradeoff
- Overfitting detection
- Dataset size considerations