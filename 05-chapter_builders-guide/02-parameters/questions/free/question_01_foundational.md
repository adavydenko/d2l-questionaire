# Question 1 - Foundational (Easy)

## **Question Type:** Multiple Choice
## **Difficulty Level:** Easy
## **Learning Objective:** Test basic understanding of parameter class structure in deep learning frameworks
## **Estimated Time:** 3 minutes

---

## **Question:**
In deep learning frameworks like PyTorch, when you access a model parameter such as `net[2].weight`, what type of object do you get?

A) A simple numerical tensor/array  
B) A parameter class instance containing values, gradients, and metadata  
C) A string representation of the weight values  
D) A function that computes the weights dynamically  

---

## **Correct Answer:** B

## **Detailed Explanation:**

**Correct Answer (B):** When accessing parameters in frameworks like PyTorch, you get a parameter class instance (e.g., `torch.nn.parameter.Parameter`) that contains not just the numerical values but also gradients, metadata, and other information. To access the actual numerical values, you need to use `.data` (e.g., `net[2].weight.data`).

**Why other options are incorrect:**
- **A)** This is incorrect because the parameter object is more complex than just numerical values
- **C)** Parameters are not string representations
- **D)** Parameters are stored objects, not dynamically computed functions

**Reference to Material:** The chapter specifically states: "Parameters are instances of a parameter class" and "Parameters are complex objects containing values, gradients, and other information. The numerical value must be explicitly accessed."

---

## **Related Concepts:**
- Parameter classes in deep learning frameworks
- Difference between parameter objects and their underlying data
- Gradient storage in parameter objects
- Framework-specific parameter access methods