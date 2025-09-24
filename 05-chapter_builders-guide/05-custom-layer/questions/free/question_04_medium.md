# Question 4: Application Scenario

**Question Type:** Short Answer  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to apply custom layer concepts to solve a practical problem

## Question Text

A researcher wants to create a custom layer that normalizes input data by dividing each element by the maximum absolute value in the tensor. This layer should not have any learnable parameters.

1. What base class should they inherit from in PyTorch?
2. What should the forward method return for an input tensor `X`?
3. Explain why this layer doesn't need learnable parameters.
4. How would you integrate this layer into a sequential model?

## Expected Answer

1. **Base class:** `nn.Module` - This is the base class for all PyTorch neural network modules.

2. **Forward method return:** 
   ```python
   return X / torch.max(torch.abs(X))
   ```
   This divides each element by the maximum absolute value in the tensor.

3. **Why no learnable parameters:** This layer performs a deterministic mathematical transformation that doesn't require learning. The normalization is based entirely on the input data's statistics (maximum absolute value), not on parameters that need to be optimized during training.

4. **Integration into sequential model:**
   ```python
   net = nn.Sequential(
       nn.Linear(input_size, hidden_size),
       CustomNormalizationLayer(),  # Our custom layer
       nn.ReLU(),
       nn.Linear(hidden_size, output_size)
   )
   ```

## Detailed Explanation

This question tests the understanding of:
- **Inheritance patterns** in custom layer implementation
- **Stateless transformations** that don't require learnable parameters
- **Mathematical operations** in tensor computations
- **Model composition** using custom layers

The normalization by maximum absolute value is useful for ensuring all values are in the range [-1, 1], which can help with training stability.

## Estimated Time to Answer
5-7 minutes

## Related Concepts/Topics
- Data normalization techniques
- Stateless vs. stateful layers
- Tensor operations (max, abs, division)
- Sequential model construction
- Training stability and data preprocessing