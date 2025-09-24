# Question 1: Weight Decay Fundamentals

**Question Type**: Multiple Choice  
**Difficulty Level**: Easy  
**Learning Objective**: Test basic understanding of weight decay purpose and definition

## Question Text

What is the primary purpose of weight decay in deep learning?

A) To increase the learning rate during training  
B) To prevent overfitting by constraining the magnitude of model weights  
C) To add more parameters to the model  
D) To speed up the convergence of gradient descent  

## Correct Answer
**B) To prevent overfitting by constraining the magnitude of model weights**

## Answer Explanations

**Correct (B)**: Weight decay is a regularization technique that adds a penalty term (typically the squared L2 norm of weights) to the loss function. This penalty encourages the model to keep weights small, which reduces model complexity and helps prevent overfitting - especially when the model has more parameters than training examples.

**Incorrect Options**:
- **A)** Weight decay actually has the opposite effect - it can slow down convergence by adding constraints to the optimization process
- **C)** Weight decay doesn't add parameters; it constrains existing parameters
- **D)** While regularization can help with convergence stability, the primary purpose is overfitting prevention, not speed

## Estimated Time
2-3 minutes

## Related Concepts
- Overfitting
- Regularization techniques
- L2 regularization
- Model complexity
- Generalization