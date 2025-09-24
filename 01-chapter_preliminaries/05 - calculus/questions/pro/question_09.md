# Question 9: Application - Chain Rule in Nested Functions

**Question Number:** 9  
**Question Type:** Application  
**Difficulty Level:** Medium  
**Learning Objective:** Students will apply the chain rule to compute derivatives of nested functions typical in deep learning architectures

## Question Text

Consider a simple 2-layer neural network computation:
- $z_1 = w_1x + b_1$ (first layer, linear)
- $a_1 = \sigma(z_1)$ where $\sigma(z) = \frac{1}{1+e^{-z}}$ (sigmoid activation)
- $z_2 = w_2a_1 + b_2$ (second layer, linear)  
- $L = \frac{1}{2}(z_2 - y)^2$ (loss function)

Using the chain rule, find $\frac{\partial L}{\partial w_1}$ step by step. 

**Given information:** 
- $\frac{d\sigma}{dz} = \sigma(z)(1-\sigma(z))$ (sigmoid derivative)
- Express your final answer in terms of the intermediate variables

## Correct Answer

$$\frac{\partial L}{\partial w_1} = (z_2 - y) \cdot w_2 \cdot \sigma(z_1)(1-\sigma(z_1)) \cdot x$$

or equivalently:
$$\frac{\partial L}{\partial w_1} = (z_2 - y) \cdot w_2 \cdot a_1(1-a_1) \cdot x$$

## Detailed Explanation

**Chain Rule Application:**

To find $\frac{\partial L}{\partial w_1}$, we trace the dependency path:
$$w_1 \rightarrow z_1 \rightarrow a_1 \rightarrow z_2 \rightarrow L$$

The chain rule gives us:
$$\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial z_2} \cdot \frac{\partial z_2}{\partial a_1} \cdot \frac{\partial a_1}{\partial z_1} \cdot \frac{\partial z_1}{\partial w_1}$$

**Step-by-Step Calculation:**

**Step 1: $\frac{\partial L}{\partial z_2}$**
$$L = \frac{1}{2}(z_2 - y)^2$$
$$\frac{\partial L}{\partial z_2} = (z_2 - y)$$

**Step 2: $\frac{\partial z_2}{\partial a_1}$**
$$z_2 = w_2a_1 + b_2$$
$$\frac{\partial z_2}{\partial a_1} = w_2$$

**Step 3: $\frac{\partial a_1}{\partial z_1}$**
$$a_1 = \sigma(z_1) = \frac{1}{1+e^{-z_1}}$$
$$\frac{\partial a_1}{\partial z_1} = \sigma(z_1)(1-\sigma(z_1)) = a_1(1-a_1)$$

**Step 4: $\frac{\partial z_1}{\partial w_1}$**
$$z_1 = w_1x + b_1$$
$$\frac{\partial z_1}{\partial w_1} = x$$

**Final Result:**
Multiplying all terms together:
$$\frac{\partial L}{\partial w_1} = (z_2 - y) \cdot w_2 \cdot a_1(1-a_1) \cdot x$$

**Alternative Notation:**
Since $a_1 = \sigma(z_1)$:
$$\frac{\partial L}{\partial w_1} = (z_2 - y) \cdot w_2 \cdot \sigma(z_1)(1-\sigma(z_1)) \cdot x$$

**Deep Learning Interpretation:**

1. **Error Signal:** $(z_2 - y)$ represents how much the final output deviates from target
2. **Weight Propagation:** $w_2$ shows how the error propagates through the second layer weight
3. **Activation Gradient:** $a_1(1-a_1)$ is the sigmoid's local gradient, showing how sensitive the activation is
4. **Input Influence:** $x$ shows how the input affects this weight's contribution

**Backpropagation Pattern:**
This demonstrates the classic backpropagation flow:
- Start with loss gradient
- Multiply by local gradients as we move backward
- Each layer contributes its local derivative to the chain

**Why Sigmoid Can Cause Problems:** 
Note that $\sigma(z)(1-\sigma(z))$ reaches maximum 0.25 at $z=0$ and approaches 0 for large $|z|$. This can lead to vanishing gradients in deep networks.

## Estimated Time to Answer
7-8 minutes

## Related Concepts/Topics
- Backpropagation algorithm
- Neural network gradients
- Activation function derivatives
- Vanishing gradient problem
- Chain rule in deep networks
- Error propagation