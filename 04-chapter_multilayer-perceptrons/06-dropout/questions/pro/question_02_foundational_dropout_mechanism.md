# Question 2: Dropout Mechanism

## Question Details
- **Question Number**: 2
- **Question Type**: True/False with Explanation
- **Difficulty Level**: Easy
- **Category**: Foundational (30%)
- **Estimated Time**: 2-3 minutes

## Learning Objective
Test understanding of the basic dropout mechanism and when it is applied.

## Question
**True or False**: Dropout is applied during both training and testing phases of a neural network.

**Explain your answer in 2-3 sentences.**

## Correct Answer
**False**

## Answer Explanation

### Why This is False:
Dropout is typically applied **only during the training phase** and is disabled during testing/inference. During training, dropout randomly sets a fraction of neurons to zero to prevent overfitting. However, during testing, the full network is used without any dropout to ensure consistent and deterministic predictions.

### Key Points:
1. **Training**: Dropout is active, neurons are randomly dropped
2. **Testing**: Dropout is disabled, all neurons are used
3. **Exception**: Some researchers use dropout at test time as a heuristic to estimate prediction uncertainty

### Supporting Evidence from Material:
The chapter explicitly states: "Dropout is typically enabled only during the training phase. It is usually disabled at test time, and the full network is used."

## Related Concepts
- Training vs. inference modes
- Stochastic vs. deterministic behavior
- Model uncertainty estimation
- Regularization during training

## Reference from Material
Direct quote: "Training-only application: Dropout is typically enabled only during the training phase. It is usually disabled at test time, and the full network is used."