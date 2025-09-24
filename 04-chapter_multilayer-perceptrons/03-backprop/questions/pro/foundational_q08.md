# Foundational Question 8: L2 Regularization Concept

**Difficulty Level:** Easy  
**Learning Objective:** Students will identify the basic concept and purpose of L2 regularization (weight decay)  
**Format:** Multiple Choice  
**Estimated Time:** 70 seconds

## Question

L2 regularization (weight decay) in neural networks works by:

A) Randomly setting some weights to zero during training  
B) Adding a penalty term based on the sum of squared weights to the loss function  
C) Reducing the learning rate as training progresses  
D) Normalizing the inputs to each layer

## Answer

**Correct Answer:** B

## Explanation

L2 regularization adds a penalty term (λ × sum of squared weights) to the original loss function, where λ is the regularization strength. This penalty encourages the network to use smaller weights, which helps prevent overfitting by reducing model complexity. The term "weight decay" comes from the fact that this regularization causes weights to shrink (decay) toward zero during optimization.

## Related Concepts

- Overfitting prevention
- Regularization techniques
- Model complexity
- Hyperparameter tuning