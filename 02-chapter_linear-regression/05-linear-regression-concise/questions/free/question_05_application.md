# Question 5: Model Architecture Understanding

**Question Type:** Short Answer  
**Difficulty Level:** Medium  
**Learning Objective:** Apply knowledge of linear regression architecture to describe model components

## Question Text

Explain the architecture of the LinearRegression model implemented using high-level APIs. Specifically describe:
1. The type and number of layers used
2. The input and output dimensions
3. How the framework handles dimension inference

## Correct Answer

1. **Layer type and number:** The model uses a single fully connected (dense/linear) layer
2. **Dimensions:** Input dimension can vary (typically 2 features in the example), output dimension is 1 (single scalar prediction)
3. **Dimension inference:** Frameworks like PyTorch (`LazyLinear`) and Keras can automatically infer input dimensions from the first batch of data, eliminating the need to specify input size explicitly

## Detailed Explanation

**Architecture Components:**
- **Single Layer:** One linear/dense layer (`nn.LazyLinear(1)` in PyTorch, `nn.Dense(1)` in others)
- **No activation function:** Linear regression uses identity activation (no non-linearity)
- **Scalar output:** Single neuron for regression prediction

**Dimension Handling:**
- **Lazy initialization:** Some frameworks (PyTorch's LazyLinear, Keras) defer weight initialization until first forward pass
- **Automatic inference:** Input dimensions determined from first batch
- **Benefits:** Reduces boilerplate code, prevents dimension mismatch errors

**Mathematical representation:** f(x) = Wx + b
- W: weight matrix (learned)
- x: input features
- b: bias term (learned)

## Estimated Time to Answer
4-5 minutes

## Related Concepts/Topics
- Neural network architecture
- Lazy initialization
- Linear transformations
- Framework design patterns
