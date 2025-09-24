# 5.1. Multilayer Perceptrons - Complete Educational Content
**Source:** Dive into Deep Learning 1.0.3 Documentation  
**URL:** https://d2l.ai/chapter_multilayer-perceptrons/mlp.html  
**Date Extracted:** 2025-09-17  

## Chapter Overview
This chapter introduces Multilayer Perceptrons (MLPs) as a fundamental building block for deep neural networks, explaining how they overcome the inherent limitations of simpler linear models through the introduction of hidden layers and non-linear activation functions.

---

## 5.1. Multilayer Perceptrons

### Learning Objectives
After completing this chapter, students should be able to:
1. Understand the limitations of linear models and why hidden layers are necessary
2. Explain the architecture and mathematical formulation of multilayer perceptrons
3. Understand the critical role of non-linear activation functions
4. Compare and contrast different activation functions (ReLU, Sigmoid, Tanh)
5. Implement and visualize activation functions in multiple deep learning frameworks

---

## 5.1.1. Hidden Layers

The evolution from linear models to multilayer perceptrons represents a crucial step in the development of deep learning. This section explores why hidden layers are essential and how they enable neural networks to learn complex patterns.

### 5.1.1.1. Limitations of Linear Models

Linear models, while foundational in machine learning, impose significant constraints on the types of patterns they can learn. The primary limitation is the **assumption of monotonicity** - that the relationship between input features and output predictions should be consistently increasing or decreasing.

#### Examples of Non-Linear Relationships:

**1. Loan Default Prediction:**
- Linear model assumption: Higher income → Lower default probability (monotonic)
- Reality: Very low income (financial stress) AND very high income (overconfidence) might both increase default risk
- The relationship is U-shaped, not linear

**2. Health Prediction from Body Temperature:**
- Linear model assumption: Higher temperature → Worse health (monotonic)
- Reality: Both hypothermia (too low) and fever (too high) indicate poor health
- Optimal health occurs at normal temperature (~98.6°F)

**3. Image Classification (e.g., Cats vs. Dogs):**
- Linear models assume each pixel contributes independently to classification
- Reality: The meaning of a pixel depends heavily on its context and neighboring pixels
- A dark pixel might indicate a cat's nose or a dog's eye depending on surrounding features

#### Mathematical Limitations:

For an input **X ∈ ℝⁿˣᵈ** with n examples and d features, a linear model produces:
```
O = XW + b
```
Where the contribution of each feature is strictly additive and weighted linearly.

### 5.1.1.2. Incorporating Hidden Layers

To overcome linear model limitations, we introduce **hidden layers** between the input and output layers. These hidden layers serve as intermediate representations that can capture complex, non-linear patterns in the data.

#### MLP Architecture:

A basic MLP consists of:
- **Input layer:** Raw features
- **Hidden layer(s):** Intermediate representations
- **Output layer:** Final predictions

#### Mathematical Formulation:

For a single hidden layer MLP:
- Input: **X ∈ ℝⁿˣᵈ** (n examples, d features)
- Hidden layer: **H ∈ ℝⁿˣʰ** (h hidden units)
- Output: **O ∈ ℝⁿˣᵇ** (q outputs)

**Figure 5.1.1:** An MLP with a hidden layer of five hidden units
![MLP Architecture Diagram](https://d2l.ai/_images/mlp.svg)

### 5.1.1.3. From Linear to Nonlinear

#### The Problem with Stacked Linear Transformations:

Consider an MLP without activation functions:
```
H = XW⁽¹⁾ + b⁽¹⁾
O = HW⁽²⁾ + b⁽²⁾
```

Substituting the first equation into the second:
```
O = (XW⁽¹⁾ + b⁽¹⁾)W⁽²⁾ + b⁽²⁾
O = XW⁽¹⁾W⁽²⁾ + b⁽¹⁾W⁽²⁾ + b⁽²⁾
O = XW + b
```

Where `W = W⁽¹⁾W⁽²⁾` and `b = b⁽¹⁾W⁽²⁾ + b⁽²⁾`

**Key Insight:** Multiple linear layers collapse to a single linear transformation!

#### The Solution: Non-Linear Activation Functions

To prevent this collapse, we apply a non-linear **activation function** σ element-wise:

```
H = σ(XW⁽¹⁾ + b⁽¹⁾)
O = HW⁽²⁾ + b⁽²⁾
```

Popular choice: **ReLU (Rectified Linear Unit)**
```
σ(x) = max(0, x)
```

#### Multi-Layer Architecture:

For deeper networks:
```
H⁽¹⁾ = σ₁(XW⁽¹⁾ + b⁽¹⁾)
H⁽²⁾ = σ₂(H⁽¹⁾W⁽²⁾ + b⁽²⁾)
⋮
O = H⁽ᴸ⁻¹⁾W⁽ᴸ⁾ + b⁽ᴸ⁾
```

### 5.1.1.4. Universal Approximators

#### Theoretical Foundation:

**Universal Approximation Theorem (Cybenko, 1989; Hornik, 1991):**
- An MLP with just one hidden layer can approximate any continuous function to arbitrary accuracy
- Requires: sufficient hidden units, appropriate weights, and non-linear activation
- **Important caveat:** The theorem guarantees existence but says nothing about learning efficiency

#### Practical Implications:

1. **Width vs. Depth:** While single hidden layers are theoretically sufficient, deeper networks can approximate many functions more compactly
2. **Learnability:** Finding the optimal weights remains a significant challenge
3. **Modern Frameworks:** Tools like PyTorch, TensorFlow abstract away derivative calculations, making MLPs practical

---

## 5.1.2. Activation Functions

Activation functions are the non-linear components that give neural networks their expressive power. This section explores the three most fundamental activation functions.

### 5.1.2.1. ReLU Function

The **Rectified Linear Unit (ReLU)** has become the dominant activation function in modern deep learning.

#### Mathematical Definition:
```
ReLU(x) = max(x, 0)
```

#### Properties:
- **Piecewise linear:** Linear for x > 0, zero for x ≤ 0
- **Computationally efficient:** Simple max operation
- **Derivative:** 1 for x > 0, 0 for x ≤ 0
- **Range:** [0, ∞)

#### Code Examples:

**PyTorch Implementation:**
```python
%matplotlib inline
import torch
from d2l import torch as d2l

x = torch.arange(-8.0, 8.0, 0.1, requires_grad=True)
y = torch.relu(x)
d2l.plot(x.detach(), y.detach(), 'x', 'relu(x)', figsize=(5, 2.5))
```

**Derivative Visualization:**
```python
y.backward(torch.ones_like(x), retain_graph=True)
d2l.plot(x.detach(), x.grad, 'x', 'grad of relu', figsize=(5, 2.5))
```

#### Advantages:
1. **Mitigates vanishing gradients:** Derivative is 1 for positive inputs
2. **Sparse activation:** Many neurons output zero
3. **Computational efficiency:** No expensive operations (exp, tanh)

#### Variants:

**Parametric ReLU (pReLU):**
```
pReLU(x) = max(0, x) + α min(0, x)
```
Where α is a learnable parameter.

### 5.1.2.2. Sigmoid Function

The sigmoid function was historically popular, especially for binary classification.

#### Mathematical Definition:
```
sigmoid(x) = 1 / (1 + exp(-x))
```

#### Properties:
- **Range:** (0, 1)
- **S-shaped curve:** Smooth, differentiable everywhere
- **Interpretation:** Can represent probabilities
- **Symmetric around x = 0**

#### Derivative:
```
d/dx sigmoid(x) = sigmoid(x)(1 - sigmoid(x))
```

#### Code Examples:

**PyTorch Implementation:**
```python
y = torch.sigmoid(x)
d2l.plot(x.detach(), y.detach(), 'x', 'sigmoid(x)', figsize=(5, 2.5))

# Derivative
x.grad.data.zero_()
y.backward(torch.ones_like(x), retain_graph=True)
d2l.plot(x.detach(), x.grad, 'x', 'grad of sigmoid', figsize=(5, 2.5))
```

#### Disadvantages:
1. **Vanishing gradients:** Derivative approaches 0 for large |x|
2. **Not zero-centered:** All outputs are positive
3. **Saturation:** Output saturates at extreme values

### 5.1.2.3. Tanh Function

The hyperbolic tangent function addresses some sigmoid limitations.

#### Mathematical Definition:
```
tanh(x) = (1 - exp(-2x)) / (1 + exp(-2x))
```

#### Properties:
- **Range:** (-1, 1)
- **Zero-centered:** Output centered around 0
- **Point-symmetric:** tanh(-x) = -tanh(x)
- **Stronger gradients:** Steeper than sigmoid

#### Derivative:
```
d/dx tanh(x) = 1 - tanh²(x)
```

#### Code Examples:

**PyTorch Implementation:**
```python
y = torch.tanh(x)
d2l.plot(x.detach(), y.detach(), 'x', 'tanh(x)', figsize=(5, 2.5))

# Derivative
x.grad.data.zero_()
y.backward(torch.ones_like(x), retain_graph=True)
d2l.plot(x.detach(), x.grad, 'x', 'grad of tanh', figsize=(5, 2.5))
```

#### Relationship to Sigmoid:
```
tanh(x) + 1 = 2 * sigmoid(2x)
```

#### Advantages over Sigmoid:
- Zero-centered outputs
- Stronger gradients in the linear region

#### Shared Disadvantages:
- Still suffers from vanishing gradients for extreme values

---

## 5.1.3. Summary and Discussion

### Key Takeaways:

1. **Non-linearity is essential:** Without activation functions, deep networks collapse to linear models
2. **ReLU dominance:** Modern networks predominantly use ReLU due to computational efficiency and gradient properties
3. **Historical context:** Sigmoid and tanh were important in early neural network development
4. **Framework abstraction:** Modern deep learning frameworks handle gradient computation automatically

### Modern Activation Functions:

#### GELU (Gaussian Error Linear Unit):
```
GELU(x) = x * Φ(x)
```
Where Φ(x) is the cumulative distribution function of the standard normal distribution.

#### Swish:
```
Swish(x) = x * sigmoid(βx)
```
A smooth, non-monotonic function that has shown promise in some applications.

### Choosing Activation Functions:

1. **Hidden layers:** ReLU (default choice)
2. **Output layer:** 
   - Regression: Linear (no activation)
   - Binary classification: Sigmoid
   - Multi-class classification: Softmax
   - Multi-label classification: Sigmoid

---

## 5.1.4. Exercises

These exercises test understanding of MLP concepts and activation functions:

### Exercise 1: pReLU Derivative
Compute the derivative of the pReLU function and plot it. Consider what happens when α = 0.25.

### Exercise 2: Swish Analysis  
Show that the Swish function σ(x) = x * sigmoid(βx) can be written as a composition of simpler functions. Analyze its properties.

### Exercise 3: ReLU Networks
Demonstrate that an MLP using only ReLU activation can be written as a piecewise linear function. What does this imply about the decision boundaries?

### Exercise 4: Activation Function Relationships
Show that:
```
tanh(x) + 1 = 2 * sigmoid(2x)
```

### Exercise 5: Mini-batch Considerations
Why might applying different activation functions to different examples in a mini-batch be problematic? Consider batch normalization implications.

### Exercise 6: Vanishing Gradients
For very deep networks with sigmoid activations, explain why gradients might vanish. How does ReLU help address this problem?

---

## Implementation Notes

### Framework Availability:
- **PyTorch:** Native support for all activation functions
- **MXNet:** Complete activation function library
- **JAX:** Functional programming approach to activations
- **TensorFlow:** Keras integration for easy activation specification

### Code Organization:
All code examples are available in Jupyter notebooks for each framework:
- [PyTorch Notebook](https://colab.research.google.com/github/d2l-ai/d2l-pytorch-colab/blob/master/chapter_multilayer-perceptrons/mlp.ipynb)
- [MXNet Notebook](https://colab.research.google.com/github/d2l-ai/d2l-en-colab/blob/master/chapter_multilayer-perceptrons/mlp.ipynb)
- [JAX Notebook](https://colab.research.google.com/github/d2l-ai/d2l-jax-colab/blob/master/chapter_multilayer-perceptrons/mlp.ipynb)
- [TensorFlow Notebook](https://colab.research.google.com/github/d2l-ai/d2l-tensorflow-colab/blob/master/chapter_multilayer-perceptrons/mlp.ipynb)

---

## References and Further Reading

1. **Cybenko, G. (1989)** - Universal Approximation Theorem
2. **Hornik, K. (1991)** - Multilayer feedforward networks are universal approximators
3. **Nair, V., & Hinton, G. E. (2010)** - Rectified linear units improve restricted boltzmann machines
4. **He, K., et al. (2015)** - Parametric rectified linear units
5. **Hendrycks, D., & Gimpel, K. (2016)** - Gaussian Error Linear Units (GELUs)
6. **Ramachandran, P., et al. (2017)** - Searching for activation functions

## Discussion Forums
- [PyTorch Discussion](https://discuss.d2l.ai/t/91)
- [MXNet Discussion](https://discuss.d2l.ai/t/90)
- [JAX Discussion](https://discuss.d2l.ai/t/17984)
- [TensorFlow Discussion](https://discuss.d2l.ai/t/226)

---

*This educational content is designed for university-level deep learning courses and provides comprehensive coverage of multilayer perceptrons for academic use.*