# Init Param - Question 4

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type**: Multiple Choice  
**Difficulty Level**: Medium  
**Learning Objective**: Apply knowledge to select appropriate initialization methods for specific network architectures  
**Estimated Time**: 5 minutes  
**Related Concepts**: Deep networks, ReLU activation, He initialization, gradient flow

**Question Text**: 
You are building a deep convolutional neural network with 20 layers, all using ReLU activation functions. Which initialization method would be most appropriate for the convolutional layers?

**Answer Options**:
A) Xavier normal initialization  
B) Xavier uniform initialization  
C) He normal initialization  
D) Constant initialization with value 0.01

**Correct Answer**: C

**Detailed Explanation**:
**He normal initialization** is the most appropriate choice for this scenario because:

**Why He initialization for ReLU**:
- ReLU activation zeros out negative inputs, effectively halving the variance
- He initialization compensates for this by using only fan_in in variance calculation
- Formula: weights ~ N(0, 2/fan_in) for normal distribution

**Why not other options**:
- **Xavier initialization**: Designed for symmetric activations (tanh, sigmoid), doesn't account for ReLU's asymmetry
- **Constant initialization**: Would break symmetry poorly and likely cause poor gradient flow in deep networks
- **Xavier uniform**: Same fundamental issue as Xavier normal - not optimized for ReLU

**Deep network considerations**:
- With 20 layers, proper initialization becomes even more critical
- He initialization helps maintain gradient magnitude through many ReLU layers
- Empirical studies consistently show He initialization performs better with ReLU networks

The mathematical foundation ensures that the variance of outputs remains stable as signals propagate through the deep network.

---

#