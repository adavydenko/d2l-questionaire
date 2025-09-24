# Question 5: Parameters vs Hyperparameters

**Question Type**: Classification/Categorization  
**Difficulty Level**: Easy  
**Learning Objective**: Distinguish between parameters and hyperparameters in machine learning models  
**Estimated Time**: 3 minutes  
**Related Concepts**: Model Parameters, Hyperparameters, Training Process

## Question:

Classify each of the following as either a **Parameter** (learned during training) or a **Hyperparameter** (set before training):

1. Weights (w) in the linear model  
2. Bias (b) in the linear model  
3. Learning rate (η)  
4. Minibatch size  
5. Number of training epochs  
6. The coefficients in ŷ = w^T * x + b  

## Correct Answers:
1. **Parameter** - Weights are learned during training
2. **Parameter** - Bias is learned during training  
3. **Hyperparameter** - Learning rate is set before training
4. **Hyperparameter** - Minibatch size is chosen before training
5. **Hyperparameter** - Number of epochs is decided before training
6. **Parameter** - These are the same as weights and bias, learned during training

## Explanation:

**Parameters (Learned During Training)**:
- **Weights (w)**: The coefficients that determine feature importance, updated via gradient descent
- **Bias (b)**: The intercept term, also updated during training
- **Model coefficients**: Any learnable component that the algorithm optimizes to minimize loss

**Hyperparameters (Set Before Training)**:
- **Learning rate (η)**: Controls how big steps the optimizer takes, typically between 0.001 and 0.1
- **Minibatch size**: Number of examples processed together, usually 32-256
- **Number of epochs**: How many times the algorithm sees the entire dataset

**Key Distinctions**:
1. **Parameters**: Determined by the data and learning algorithm
2. **Hyperparameters**: Chosen by the practitioner, often through experimentation
3. **Parameter updates**: Automatic via gradient descent
4. **Hyperparameter tuning**: Manual or automated search (grid search, random search)

**Why This Matters**: Poor hyperparameter choices can prevent a model from learning effectively, even with perfect data. Good hyperparameter tuning often makes the difference between success and failure in ML projects.
