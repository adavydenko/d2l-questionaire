# Model Construction - Question 2

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** True/False with Explanation  
**Difficulty Level:** Easy (Foundational)  
**Learning Objective:** Recognize the role of nn.Module as the base class for all neural network components  
**Estimated Time:** 4 minutes  
**Related Concepts:** nn.Module inheritance, PyTorch base classes, module hierarchy

**Question Text:**  
True or False: In PyTorch, every custom neural network component must inherit from nn.Module to be properly integrated into the framework's automatic differentiation system.

**Correct Answer:** True

**Detailed Explanation:**  
This statement is true. The nn.Module class is the fundamental base class for all neural network components in PyTorch. When you inherit from nn.Module, your custom class automatically gains several critical capabilities: parameter registration and management, automatic gradient computation, device placement (CPU/GPU), state dictionary serialization, and integration with optimizers. Without inheriting from nn.Module, custom components would not participate in automatic differentiation, parameters wouldn't be properly tracked, and the component couldn't be used seamlessly with other PyTorch modules. Even simple layers like nn.Linear and nn.Conv2d inherit from nn.Module, demonstrating its fundamental importance in the PyTorch ecosystem.

---