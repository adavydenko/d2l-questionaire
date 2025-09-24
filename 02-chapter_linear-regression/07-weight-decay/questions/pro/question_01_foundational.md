# Question 1: Weight Decay Definition

## Question Details
- **Question Number:** 1
- **Question Type:** Multiple Choice
- **Difficulty Level:** Easy
- **Learning Objective:** Test basic understanding of weight decay definition and purpose
- **Estimated Time:** 2 minutes

## Question

Which of the following best describes weight decay in machine learning?

A) A technique that increases the learning rate over time to speed up convergence  
B) A regularization technique that adds a penalty term to the loss function to prevent overfitting by constraining parameter values  
C) A method for reducing the number of training epochs required  
D) A data preprocessing technique that removes outliers from the dataset  

## Answer

**Correct Answer:** B

## Detailed Explanation

**Correct Answer (B):** Weight decay is indeed a regularization technique that adds a penalty term (typically the ℓ₂ norm of the weights) to the loss function. This penalty encourages the optimization algorithm to keep weights small, thus reducing model complexity and preventing overfitting. The technique is also known as ℓ₂ regularization.

**Why other answers are incorrect:**
- **A)** Weight decay does not modify the learning rate schedule. It affects the parameter updates by adding a decay factor.
- **C)** Weight decay is not about reducing training epochs. It's about constraining parameter values during training.
- **D)** Weight decay is not a data preprocessing technique. It operates on model parameters during the optimization process.

## Related Concepts/Topics
- ℓ₂ regularization
- Ridge regression
- Overfitting prevention
- Regularization techniques
- Model complexity control

## Reference
Based on content from "Dive into Deep Learning" Chapter 3.7: Weight Decay