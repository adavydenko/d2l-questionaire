# Question 3: Foundational - Data Set Definitions

## Question Details
- **Question Number:** 3
- **Type:** Fill-in-the-blank
- **Difficulty Level:** Easy
- **Estimated Time:** 5 minutes

## Learning Objective
Test knowledge of the three standard data splits used in machine learning and their specific purposes.

## Question Text
Complete the following definitions by filling in the blanks:

1. **__________ Set:** Data used to train the model parameters.

2. **__________ Set:** A portion of data held out from training, used for __________ and hyperparameter tuning. Its error estimates generalization error during development.

3. **__________ Set:** A portion of data held out from both training and validation, used to provide an __________ evaluation of the final model's generalization ability. Should ideally be touched only __________.

## Correct Answer
1. **Training** Set: Data used to train the model parameters.
2. **Validation** Set: A portion of data held out from training, used for **model selection** and hyperparameter tuning. Its error estimates generalization error during development.
3. **Test** Set: A portion of data held out from both training and validation, used to provide an **unbiased** evaluation of the final model's generalization ability. Should ideally be touched only **once**.

## Detailed Explanation
**Training Set:**
- Primary data for learning model parameters
- Used to compute training error
- Model sees this data during optimization

**Validation Set:**
- Critical for model selection without contaminating test results
- Used to estimate generalization error during development
- Helps choose between different architectures, hyperparameters, etc.
- In the d2l.ai book, reported "accuracy" is often validation accuracy

**Test Set:**
- Provides unbiased final evaluation
- Should remain untouched until final model evaluation
- **Risk of misuse:** Using test set for model selection risks overfitting to test data
- Touching it multiple times can lead to selection bias

**Common mistake:** Using the test set for model selection, which compromises its reliability.

## Related Concepts
- Model selection best practices
- Overfitting to evaluation data
- Cross-validation techniques
- Generalization error estimation

## Reference to Source Material
From d2l.ai Chapter: "Model selection should be done using a validation set, never the test set, to avoid overfitting the test data."