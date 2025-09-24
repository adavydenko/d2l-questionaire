# Model Construction - Question 1

**Author:** MiniMax Agent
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

**Answer Options:**  
A) Model → Module → Layer → Neuron  
B) Neuron → Layer → Module → Model  
C) Layer → Neuron → Module → Model  
D) Module → Layer → Neuron → Model  

**Correct Answer:** B) Neuron → Layer → Module → Model

**Detailed Explanation:**  
In PyTorch's abstraction hierarchy, the neuron is the fundamental computational unit that performs weighted sums and applies activation functions. Multiple neurons are organized into layers, which perform coordinated transformations on input data. Layers are then composed into modules (using nn.Module), which can be simple layers or complex sub-networks. Finally, modules are assembled into complete models. This hierarchical design allows for modular, reusable, and maintainable deep learning architectures. Understanding this hierarchy is crucial for effective model design and debugging.

---