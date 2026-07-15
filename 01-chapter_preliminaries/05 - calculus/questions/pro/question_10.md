# Question 10: Application - Loss Function Optimization Scenario

**Question Number:** 10  
**Question Type:** Application  
**Difficulty Level:** Medium  
**Learning Objective:** Students will analyze gradient behavior in different loss functions and understand optimization implications

## Question Text

A machine learning engineer is comparing two loss functions for a regression task:

**Loss Function A:** $L_A(\theta) = \frac{1}{n}\sum_{i=1}^{n}(f_\theta(x_i) - y_i)^2$ (Mean Squared Error)

**Loss Function B:** $L_B(\theta) = \frac{1}{n}\sum_{i=1}^{n}|f_\theta(x_i) - y_i|$ (Mean Absolute Error)

where $f_\theta(x) = \theta_1 x + \theta_2$ is a linear model.

**Scenario:** Consider a mini-batch consisting of exactly **one** sample, $(x, y) = (2, 5)$, so $n = 1$ throughout this problem. With $n=1$ the $\frac{1}{n}$ factor equals 1 and the average loss reduces to the per-sample loss.

- Current prediction: $f_\theta(x) = 3$ 
- Current parameters: $\theta_1 = 1$, $\theta_2 = 1$
- Error: $e = f_\theta(x) - y = 3 - 5 = -2$

**Questions:**
a) Calculate $\frac{\partial L_A}{\partial \theta_1}$ for this single-sample batch ($n=1$)
b) Calculate $\frac{\partial L_B}{\partial \theta_1}$ for this single-sample batch ($n=1$)
c) Explain which loss function would lead to larger parameter updates and why
d) What happens to the gradients as the prediction gets closer to the true value?

## Correct Answer

a) $\frac{\partial L_A}{\partial \theta_1} = 2 \cdot (-2) \cdot 2 = -8$

b) $\frac{\partial L_B}{\partial \theta_1} = -1 \cdot 2 = -2$ 

c) MSE (Loss A) leads to larger updates because $|-8| > |-2|$

d) MSE gradients decrease linearly with error; MAE gradients remain constant

## Detailed Explanation

**Part (a): MSE Gradient**

For Loss A: $L_A = (f_\theta(x) - y)^2$ (single sample)

Using chain rule:
$$\frac{\partial L_A}{\partial \theta_1} = \frac{\partial L_A}{\partial f_\theta} \cdot \frac{\partial f_\theta}{\partial \theta_1}$$

- $\frac{\partial L_A}{\partial f_\theta} = 2(f_\theta(x) - y) = 2(-2) = -4$
- $\frac{\partial f_\theta}{\partial \theta_1} = \frac{\partial}{\partial \theta_1}(\theta_1 x + \theta_2) = x = 2$

Therefore: $\frac{\partial L_A}{\partial \theta_1} = (-4) \cdot 2 = -8$

**Part (b): MAE Gradient**

For Loss B: $L_B = |f_\theta(x) - y|$ (single sample)

Using chain rule:
$$\frac{\partial L_B}{\partial \theta_1} = \frac{\partial L_B}{\partial f_\theta} \cdot \frac{\partial f_\theta}{\partial \theta_1}$$

- $\frac{\partial L_B}{\partial f_\theta} = \frac{\partial |f_\theta(x) - y|}{\partial f_\theta} = \text{sign}(f_\theta(x) - y)$
- Since $f_\theta(x) - y = -2 < 0$, we have $\text{sign}(-2) = -1$
- $\frac{\partial f_\theta}{\partial \theta_1} = x = 2$

Therefore: $\frac{\partial L_B}{\partial \theta_1} = (-1) \cdot 2 = -2$

**Part (c): Comparison of Update Magnitudes**

- **MSE gradient magnitude:** $|-8| = 8$
- **MAE gradient magnitude:** $|-2| = 2$

**MSE leads to larger parameter updates** because:
1. MSE gradients are proportional to the error magnitude: larger errors → larger gradients
2. The factor of 2 in MSE gradient ($2e$ vs $\text{sign}(e)$) amplifies the signal
3. This creates **adaptive behavior**: big errors get big corrections, small errors get small corrections

**Part (d): Behavior Near Target**

**MSE Gradients:**
- Proportional to error: $\frac{\partial L_A}{\partial \theta_1} = 2e \cdot x$
- As $e \rightarrow 0$, gradient $\rightarrow 0$ linearly
- **Smooth convergence** with decreasing step sizes

**MAE Gradients:**
- Constant magnitude: $\frac{\partial L_B}{\partial \theta_1} = \pm 1 \cdot x$
- Gradient magnitude remains constant until exact convergence
- Can cause **oscillation** around the minimum

**Deep Learning Implications:**

1. **MSE Advantages:**
   - Smooth optimization landscape
   - Natural learning rate decay near optima
   - Continuous gradients everywhere

2. **MAE Advantages:**
   - More robust to outliers (gradient doesn't explode)
   - Constant gradient magnitude can maintain steady progress
   - Less sensitive to extreme values

3. **Practical Considerations:**
   - MSE often preferred for regression due to smooth optimization
   - MAE useful when dataset contains outliers
   - Hybrid approaches (Huber loss) combine benefits

## Estimated Time to Answer
8-10 minutes

## Related Concepts/Topics
- Loss function choice
- Gradient magnitude analysis
- Optimization behavior
- Robustness to outliers
- Convergence properties
- Learning rate interactions