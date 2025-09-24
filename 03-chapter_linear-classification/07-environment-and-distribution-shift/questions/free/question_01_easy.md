# Question 1: Definition of Distribution Shift

**Type:** Multiple Choice  
**Difficulty:** Easy  
**Learning Objective:** Test basic understanding of distribution shift concept  
**Estimated Time:** 2 minutes

## Question

Which of the following best defines distribution shift in machine learning?

A) When the model parameters change during training  
B) When the training and test data come from different distributions  
C) When the loss function changes during optimization  
D) When the network architecture is modified  

## Answer

**Correct Answer:** B) When the training and test data come from different distributions

## Explanation

Distribution shift occurs when the training data is sampled from distribution p_S(x,y) but test data comes from a different distribution p_T(x,y). This fundamental concept is central to understanding why models may fail in deployment despite good performance on test sets.

**Why other options are incorrect:**
- A) Model parameters changing during training is normal optimization behavior
- C) Loss function changes relate to different optimization objectives, not distribution shift
- D) Architecture modifications are design choices, not distribution phenomena

## Related Concepts
- Empirical Risk Minimization
- Covariate Shift
- Domain Adaptation
- Generalization