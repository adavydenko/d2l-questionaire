# Question 2: Tensor Creation Methods

**Question Type:** Fill-in-the-blank
**Difficulty Level:** Easy
**Learning Objective:** Test knowledge of basic tensor creation functions
**Estimated Time:** 3 minutes

## Question

Complete the following statements about tensor creation methods:

1. To create a vector of evenly spaced values from 0 to n-1, use the function: `________`
2. To create a tensor filled with zeros for a given shape, use: `________`
3. To create a tensor filled with ones for a given shape, use: `________`
4. To create a tensor with random values from a standard Gaussian distribution, use: `________` (PyTorch)

## Correct Answers

1. **`arange(n)`**
2. **`zeros(shape)`**
3. **`ones(shape)`**
4. **`randn(shape)`**

## Detailed Explanation

**1. `arange(n)`:** Creates a vector of evenly spaced values from 0 (included) to n (not included), with default interval size of 1. Example: `torch.arange(12)` creates [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

**2. `zeros(shape)`:** Creates a tensor with all elements set to 0 for a given shape. Example: `torch.zeros((2, 3, 4))` creates a 2×3×4 tensor of zeros

**3. `ones(shape)`:** Creates a tensor with all elements set to 1 for a given shape. Example: `torch.ones((2, 3, 4))` creates a 2×3×4 tensor of ones

**4. `randn(shape)`:** In PyTorch, creates a tensor with elements drawn randomly from a standard Gaussian (normal) distribution with mean=0 and std=1

**Framework variations:**
- MXNet: `np.random.normal(0, 1, size=(3, 4))` for random
- JAX: `jax.random.normal(jax.random.PRNGKey(0), (3, 4))` 
- TensorFlow: `tf.random.normal(shape=[3, 4])`

## Related Concepts
- Tensor initialization
- Framework-specific syntax
- Random number generation in deep learning
- Shape specification