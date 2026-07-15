# Model Construction - Question 1

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy (Foundational)  
**Learning Objective:** Understand the basic abstractions in PyTorch model construction  
**Estimated Time:** 3 minutes  
**Related Concepts:** Core abstractions, PyTorch hierarchy, neural network components

**Question Text:**  
Which of the following represents the correct hierarchical relationship of PyTorch abstractions from smallest to largest component?

**Answer Options** (select one):

- A) Model → Module → Layer → Tensor
- B) Tensor → Layer → Module → Model
- C) Layer → Tensor → Module → Model
- D) Module → Layer → Tensor → Model  

**Correct Answer:** B) Tensor → Layer → Module → Model

**Detailed Explanation:**  
In PyTorch's abstraction hierarchy, the tensor is the fundamental data structure — a multidimensional array that carries numeric values and tracks gradients. Tensors flow through layers (e.g., `nn.Linear`, `nn.Conv2d`), which encapsulate a parameterized transformation. Layers are themselves instances of `nn.Module`, and multiple modules can be composed into larger modules or a complete model (also an `nn.Module` subclass). This hierarchical design allows for modular, reusable, and maintainable deep learning architectures. PyTorch does not formally define "Neuron" as an abstraction in this hierarchy; the neuron concept is a mathematical convenience, not a PyTorch API construct.

---
