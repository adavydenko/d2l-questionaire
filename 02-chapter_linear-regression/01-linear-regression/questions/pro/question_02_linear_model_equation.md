# Question 2: Linear Model Mathematical Form

**Question Type**: Fill in the Blank  
**Difficulty Level**: Easy  
**Learning Objective**: Test knowledge of basic linear model equation  
**Estimated Time**: 3 minutes  
**Related Concepts**: Linear Model, Mathematical Formulation, Vector Notation

## Question:

Complete the following linear regression model equation using **transposed-weight vector notation** (as used in d2l.ai):

ŷ = _______ * x + _______

Where:
- ŷ is the predicted output
- x is the input feature vector (column vector, d dimensions)
- The first blank is a row vector (the transposed weight vector)
- The second blank is a scalar representing the offset parameter
- Fill in the missing components that represent the model parameters

## Correct Answer:
ŷ = **w^T** * x + **b**

## Explanation:

**Correct Components**:
- **w^T** (or w·x): Represents the weight vector transposed. The weights determine how much influence each feature has on the prediction.
- **b**: Represents the bias term (also called intercept). This accounts for the output when all features are zero.

**Mathematical Breakdown**:
- w^T * x performs a dot product between the weight vector and feature vector
- This gives us a weighted sum of all input features
- The bias b shifts the entire function up or down
- Together, they define a hyperplane in the feature space

**Key Learning Points**:
1. The linear model is "linear" because the output is a linear combination of input features
2. Parameters w and b are learned during training to minimize prediction error
3. Vector notation w^T * x is more compact than writing w₁x₁ + w₂x₂ + ... + wₙxₙ
