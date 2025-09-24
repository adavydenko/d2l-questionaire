# Question 1: Dropout Definition and Purpose

## Question Details
- **Question Number**: 1
- **Question Type**: Multiple Choice
- **Difficulty Level**: Easy
- **Category**: Foundational (30%)
- **Estimated Time**: 2-3 minutes

## Learning Objective
Test basic understanding of dropout definition and its primary purpose in neural networks.

## Question
What is the primary purpose of dropout in neural networks?

**A)** To increase the training speed of neural networks  
**B)** To reduce overfitting by preventing co-adaptation of neurons  
**C)** To increase the number of parameters in the model  
**D)** To improve the computational efficiency during inference  

## Correct Answer
**B) To reduce overfitting by preventing co-adaptation of neurons**

## Answer Explanation

### Why B is Correct:
Dropout is a regularization technique specifically designed to reduce overfitting in neural networks. It works by randomly "dropping out" (setting to zero) a fraction of neurons during training, which prevents neurons from becoming overly dependent on specific patterns or co-adapting with each other. This forces the network to learn more robust and generalizable features.

### Why Other Options are Incorrect:
- **A) Incorrect**: Dropout actually slows down training slightly due to the additional randomization and computational overhead.
- **C) Incorrect**: Dropout doesn't change the number of parameters; it temporarily removes neurons during training.
- **D) Incorrect**: Dropout is typically disabled during inference, so it doesn't improve computational efficiency at test time.

## Related Concepts
- Regularization techniques
- Overfitting and generalization
- Co-adaptation in neural networks
- Training vs. inference behavior

## Reference from Material
As stated in the chapter: "Dropout is a regularization technique designed to reduce overfitting in neural networks" and prevents "co-adaptation" where neurons become overly dependent on each other.