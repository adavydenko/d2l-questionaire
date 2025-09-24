# Question 3: Basic Autograd Steps

## Question Details
- **Question Type**: Fill-in-the-blank / Ordering
- **Difficulty Level**: Easy (Foundational)
- **Learning Objective**: Students will recall the fundamental steps required to perform automatic differentiation
- **Estimated Time**: 5 minutes

## Question

List the four basic steps required to perform automatic differentiation in the correct order:

1. _________________ gradients to variables for which derivatives are desired
2. _________________ the computation of the target value
3. Execute the _________________ function
4. _________________ the resulting gradient

**Word Bank**: Access, Record, Attach, backpropagation

## Answer

**Correct Answer**:
1. **Attach** gradients to variables for which derivatives are desired
2. **Record** the computation of the target value
3. Execute the **backpropagation** function
4. **Access** the resulting gradient

## Explanation

**Step-by-Step Process**:

1. **Attach**: Tell the framework which variables need gradients computed
   - Example: `x.requires_grad_(True)` in PyTorch
   - This marks variables as "trainable" or "differentiable"

2. **Record**: Perform the forward computation while building the computational graph
   - Example: `y = 2 * x.T @ x`
   - The framework tracks all operations automatically

3. **Execute backpropagation**: Trigger the backward pass to compute gradients
   - Example: `y.backward()`
   - Applies chain rule through the computational graph

4. **Access**: Retrieve the computed gradients for use
   - Example: `print(x.grad)`
   - Gradients are stored in the `.grad` attribute

**Why this order matters**:
- Must attach gradients first to enable tracking
- Recording builds the necessary computational graph
- Backpropagation requires the complete graph
- Accessing gradients is only possible after computation

## Related Concepts
- Gradient attachment mechanisms
- Forward pass vs backward pass
- Computational graph construction
- Variable tracking in deep learning frameworks

## Reference Material
Based on d2l.ai Chapter: Automatic Differentiation

---
*MiniMax Agent - Educational Content Creator*