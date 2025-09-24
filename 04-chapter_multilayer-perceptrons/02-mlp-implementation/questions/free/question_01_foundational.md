# Question 1: Foundational (Easy)

## Question Type: Multiple Choice
## Difficulty Level: Easy
## Learning Objective: Understand basic MLP architecture and parameter requirements
## Estimated Time: 2-3 minutes

## Question:
In the multilayer perceptron implementation for Fashion-MNIST classification, how many weight matrices and bias vectors are required for a single hidden layer network?

**A)** 1 weight matrix and 1 bias vector  
**B)** 2 weight matrices and 2 bias vectors  
**C)** 3 weight matrices and 2 bias vectors  
**D)** 2 weight matrices and 1 bias vector

## Correct Answer: B

## Detailed Explanation:
**Correct (B):** A single hidden layer MLP requires exactly 2 weight matrices and 2 bias vectors:
- W1: Weight matrix connecting input layer (784 features) to hidden layer (256 units)
- b1: Bias vector for the hidden layer (256 elements)
- W2: Weight matrix connecting hidden layer (256 units) to output layer (10 classes)
- b2: Bias vector for the output layer (10 elements)

**Why other options are incorrect:**
- **A)** Too few parameters - would only represent a single layer transformation
- **C)** Too many weight matrices - only 2 transformations occur (input→hidden, hidden→output)
- **D)** Missing one bias vector - each layer needs its own bias vector

## Related Concepts:
- Neural network architecture
- Parameter initialization
- Weight matrices and bias vectors
- Forward propagation

## Reference to Material:
As shown in the code: `self.W1`, `self.b1`, `self.W2`, `self.b2` are the four essential parameters for the MLP implementation.