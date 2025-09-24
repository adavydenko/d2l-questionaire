# Question 2: Foundational (Easy)

## Question Type
**True/False with Explanation**

## Difficulty Level
**Easy**

## Learning Objective
Students will understand the concept and benefits of lazy initialization in neural network layers.

## Estimated Time
**4-5 minutes**

## Question Text
**True or False:** In PyTorch, `nn.LazyLinear(1)` requires you to specify both the input and output dimensions when creating a linear layer for regression.

**Explain your answer in 2-3 sentences.**

## Correct Answer
**False**

## Detailed Explanation

**Answer: False**

The statement is **false**. `nn.LazyLinear(1)` only requires specifying the output dimension (1 in this case for single output regression). The key advantage of "lazy" layers is that they automatically infer the input dimension when data is first passed through the layer during the forward pass.

**Key Points:**

1. **Lazy Initialization:** `LazyLinear` uses lazy initialization, meaning it doesn't need the input dimension at creation time.

2. **Automatic Inference:** The input dimension is automatically determined when the first batch of data flows through the layer.

3. **Simplified API:** This eliminates the need to explicitly specify input dimensions, making the code more flexible and less error-prone.

4. **Comparison:** Traditional `nn.Linear(input_dim, output_dim)` requires both dimensions, while `nn.LazyLinear(output_dim)` only needs the output dimension.

**Example from the material:**
```python
self.net = nn.LazyLinear(1)  # Only output dimension specified
# Input dimension will be inferred automatically on first forward pass
```

## Related Concepts
- Neural network layer initialization
- PyTorch tensor operations
- Framework design patterns
- Shape inference in deep learning

## Reference to Material
Section 3.5.1: "we only need to tell PyTorch the output dimension... PyTorch's LazyLinear will infer the input dimension automatically."
