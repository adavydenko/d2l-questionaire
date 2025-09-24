# Question 1 - Easy

## Question Type
Multiple Choice

## Difficulty Level
Easy

## Learning Objective
Define and recognize distribution shift

## Question
What is distribution shift in machine learning?

## Answer Options
A. When the training data is shuffled randomly before model training
B. When the training data distribution p_S(x,y) differs from the test/deployment data distribution p_T(x,y)
C. When the model parameters shift during training
D. When the loss function changes between training and testing

## Correct Answer
B

## Detailed Explanation
Distribution shift occurs when the distribution of training data p_S(x,y) differs from the distribution of test or deployment data p_T(x,y). This mismatch can severely impact model performance because the model learns patterns from one distribution but is evaluated on another. This is a fundamental challenge in real-world ML deployment where conditions change between training and application.

## Estimated Time
2 minutes

## Related Concepts
Empirical Risk, Generalization, Model Deployment

---
*Generated for Deep Learning Course - Environment and Distribution Shift*  
*Author: MiniMax Agent*  
*Date: 2025-09-19*
