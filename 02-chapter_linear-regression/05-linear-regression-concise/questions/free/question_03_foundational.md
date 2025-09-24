# Question 3: Parameter Initialization

**Question Type:** True/False  
**Difficulty Level:** Easy  
**Learning Objective:** Understand standard parameter initialization practices for linear layers

## Question Text

True or False: In the linear regression implementation using high-level APIs, weights are typically initialized from a normal distribution with mean 0 and standard deviation 0.01, while biases are initialized to 0.

## Correct Answer
True

## Detailed Explanation

**Answer: True**

This is the standard initialization strategy shown in the material:

**Weight Initialization:**
- Mean: 0 (ensures no initial bias toward any direction)
- Standard deviation: 0.01 (small values prevent exploding gradients)
- Distribution: Normal/Gaussian

**Bias Initialization:**
- Value: 0 (neutral starting point)

**Framework Examples:**
- PyTorch: `net.weight.data.normal_(0, 0.01)` and `net.bias.data.fill_(0)`
- MXNet: `init.Normal(sigma=0.01)`
- JAX: `nn.initializers.normal(0.01)`
- TensorFlow: `tf.initializers.RandomNormal(stddev=0.01)`

**Why this matters:**
- Proper initialization prevents vanishing/exploding gradients
- Small random weights break symmetry
- Zero bias allows the model to learn appropriate offsets

## Estimated Time to Answer
1-2 minutes

## Related Concepts/Topics
- Neural network initialization
- Gradient flow
- Parameter symmetry breaking
- Framework-specific initialization methods
