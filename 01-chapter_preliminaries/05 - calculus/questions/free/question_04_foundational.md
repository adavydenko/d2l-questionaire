# Question 4: Foundational - Gradient Direction and Descent

**Question Type:** True/False with explanation  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of what the gradient direction implies for optimization  
**Estimated Time:** 4 minutes

## Question:
**True or False:** In gradient descent, model parameters are updated by moving in the direction of the gradient $\nabla_{\mathbf{w}} L(\mathbf{w})$ of the loss function.

## Correct Answer:
**False**

## Detailed Explanation:

**Why False:** Gradient descent moves parameters in the *opposite* direction of the gradient — that is, it subtracts a scaled gradient from the current parameters:

$$\mathbf{w} \leftarrow \mathbf{w} - \eta \, \nabla_{\mathbf{w}} L(\mathbf{w})$$

where $\eta > 0$ is the learning rate.

The gradient $\nabla_{\mathbf{w}} L(\mathbf{w})$ points in the direction of **steepest increase** of the loss. To *minimize* the loss we must move in the direction of steepest *decrease*, which is exactly $-\nabla_{\mathbf{w}} L(\mathbf{w})$.

**Example:** For $L(w) = w^2$, the gradient is $\frac{dL}{dw} = 2w$. Starting at $w = 3$, the gradient is positive (pointing right toward larger $w$), but to reduce the loss we step left: $w \leftarrow 3 - \eta \cdot 6$.

## Related Concepts:
- Gradient as direction of steepest ascent
- Learning rate and step size
- Gradient descent optimization
- Parameter updates in neural networks

## Reference Material:
The gradient vector points in the direction of steepest increase of the function. Gradient descent exploits this by taking steps in the negative gradient direction to minimize loss functions in deep learning.