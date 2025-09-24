# Question 2 - Foundational (Easy)

## **Question Type:** True/False
## **Difficulty Level:** Easy
## **Learning Objective:** Test understanding of gradient availability before backpropagation
## **Estimated Time:** 2 minutes

---

## **Question:**
**True or False:** In PyTorch, the gradient of a parameter (accessible via `.grad`) is always available immediately after model initialization, even before any backpropagation has occurred.

---

## **Correct Answer:** False

## **Detailed Explanation:**

**Answer: False**

The gradient of a parameter is initially `None` before any backpropagation has occurred. Gradients are only computed and stored during the backward pass of training. The chapter demonstrates this with the example: `net[2].weight.grad == None` returns `True` before backpropagation.

**Key Points:**
- Parameters are initialized with their `.grad` attribute set to `None`
- Gradients are computed during backpropagation (`.backward()` call)
- Only after backpropagation will `.grad` contain actual gradient values
- This applies across frameworks (PyTorch, MXNet, etc.)

**Reference to Material:** The chapter shows the code example `net[2].weight.grad==None` returning `True`, demonstrating that gradients are initially `None`.

---

## **Related Concepts:**
- Gradient computation in neural networks
- Backpropagation process
- Parameter initialization
- Training loop mechanics