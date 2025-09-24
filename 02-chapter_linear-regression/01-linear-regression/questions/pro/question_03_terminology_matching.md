# Question 3: Key Terminology Matching

**Question Type**: Matching/True-False  
**Difficulty Level**: Easy  
**Learning Objective**: Test understanding of essential linear regression terminology  
**Estimated Time**: 4 minutes  
**Related Concepts**: Terminology, Features, Labels, Parameters, Dataset

## Question:

Match each term with its correct definition. Mark each statement as TRUE or FALSE:

1. **Features**: The target numerical values we want to predict  
2. **Labels**: The input variables/covariates used for making predictions  
3. **Weights**: Parameters that determine the influence of each feature on the prediction  
4. **Bias**: The parameter that represents the intercept when all features are zero  
5. **Training Dataset**: Data used to evaluate the final model performance  
6. **Validation Dataset**: Data used to tune hyperparameters and assess generalization  

## Correct Answers:
1. **FALSE** - Features are the input variables, not the target values
2. **FALSE** - Labels are the target values, not the input variables  
3. **TRUE** - Weights determine feature influence on predictions
4. **TRUE** - Bias is the intercept term
5. **FALSE** - Training dataset is used to learn model parameters, not final evaluation
6. **TRUE** - Validation dataset helps with hyperparameter tuning and generalization assessment

## Explanation:

**Correct Definitions**:
1. **Features**: Input variables/covariates (x) used for prediction (e.g., house area, age)
2. **Labels**: Target numerical values (y) we want to predict (e.g., house prices)
3. **Weights**: Parameters (w) learned during training that determine feature importance
4. **Bias**: Intercept parameter (b) that shifts the prediction regardless of feature values
5. **Training Dataset**: Data used during the learning process to update model parameters
6. **Validation Dataset**: Separate data used to assess model quality and prevent overfitting

**Common Confusions**:
- Students often confuse features (inputs) with labels (targets)
- Training vs. validation vs. test datasets serve different purposes in the ML pipeline
- Weights and bias are both "parameters" but serve different mathematical roles

**Memory Aid**: Think of a house price prediction: features are "what you know" (area, age), labels are "what you want to predict" (price).
