# Question 4: Dropout Probability Configuration

## Question Details
- **Question Number**: 4
- **Question Type**: Multiple Choice
- **Difficulty Level**: Easy
- **Category**: Foundational (30%)
- **Estimated Time**: 2-3 minutes

## Learning Objective
Test understanding of how dropout probabilities are typically configured across different layers.

## Question
How are dropout probabilities typically configured across different layers in a neural network?

**A)** Higher dropout probabilities for layers closer to the input  
**B)** Lower dropout probabilities for layers closer to the input  
**C)** Same dropout probability for all layers  
**D)** Random dropout probabilities for each layer  

## Correct Answer
**B) Lower dropout probabilities for layers closer to the input**

## Answer Explanation

### Why B is Correct:
Layers closer to the input typically use **lower dropout probabilities** because:

1. **Information Preservation**: Input layers contain raw, essential information that should be preserved
2. **Feature Hierarchy**: Early layers learn fundamental features that deeper layers depend on
3. **Gradient Flow**: Lower dropout near input helps maintain better gradient flow during backpropagation
4. **Common Practice**: It's standard practice to use decreasing dropout probabilities from output to input

### Typical Configuration Pattern:
- **Input layer**: No dropout or very low (0.1-0.2)
- **Hidden layers**: Moderate dropout (0.2-0.5)
- **Output layer**: Higher dropout (0.5-0.8) or no dropout

### Why Other Options are Incorrect:
- **A) Incorrect**: Higher dropout near input would destroy too much essential information
- **C) Incorrect**: Same probability doesn't account for the different roles of layers
- **D) Incorrect**: Random probabilities would be inefficient and unprincipled

## Related Concepts
- Layer-wise regularization strategies
- Information flow in neural networks
- Feature hierarchy in deep learning
- Hyperparameter tuning

## Reference from Material
The chapter mentions: "Different dropout probabilities (p) can be set for different layers, commonly with lower probabilities for layers closer to the input."