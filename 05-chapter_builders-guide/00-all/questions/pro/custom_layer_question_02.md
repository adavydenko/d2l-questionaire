# Custom Layer - Question 2

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 2: Foundational (Easy)

**Question Type:** True/False with Explanation  
**Difficulty Level:** Easy  
**Learning Objective:** Recognize the importance of base class inheritance in custom layer implementation  
**Estimated Time:** 4 minutes  
**Related Concepts:** Object-oriented programming, framework architecture, nn.Module inheritance

### Question Text:
True or False: When creating custom layers in PyTorch, inheriting from nn.Module is optional and primarily serves as a coding convention rather than a functional requirement.

**Correct Answer:** False

**Detailed Explanation:**
This statement is false. Inheriting from nn.Module in PyTorch is not optional—it's a functional requirement for proper layer implementation. The nn.Module base class provides essential functionality including:

1. **Parameter Registration**: Automatically tracks and registers parameters for optimization
2. **Training/Evaluation Modes**: Enables switching between training and evaluation states
3. **Device Management**: Handles moving parameters between CPU and GPU
4. **Hook System**: Supports forward and backward hooks for debugging and analysis
5. **State Dict Management**: Enables saving and loading model states
6. **Gradient Management**: Integrates with PyTorch's automatic differentiation system

Without inheriting from nn.Module, custom layers would not integrate properly with PyTorch's training pipeline, optimizers wouldn't find the parameters, and many essential features would be unavailable. Similar principles apply to other frameworks (like tf.keras.layers.Layer in TensorFlow).

---