# Question 2: Tensor Creation Methods

**Question Type:** Fill-in-the-blank  
**Difficulty Level:** Easy  
**Learning Objective:** Students can recall basic tensor creation functions  
**Estimated Time:** 2 minutes  

## Question Text

Complete the following tensor creation methods:

1. To create a vector of evenly spaced values starting at 0: `_________(n)`
2. To create a tensor filled with zeros: `_________(shape)` (where `shape` is a tuple, e.g. `(2, 3)`)
3. To create a tensor filled with ones: `_________(shape)` (where `shape` is a tuple, e.g. `(2, 3)`)
4. To create a tensor with random values from standard normal distribution: `_________(shape)` — write the **function name only** (e.g., `foo` not `foo(2, 3)`)

## Correct Answers
1. `arange(n)`
2. `zeros(shape)`
3. `ones(shape)`
4. `randn` (PyTorch) or `random.normal` (NumPy/JAX) — function name only; shape arguments are passed at call time

## Detailed Explanation

These are the fundamental tensor creation methods covered in the material:

1. **arange(n):** Creates values from 0 (included) to n (excluded) with default interval of 1
2. **zeros(shape):** Constructs tensors with all elements set to 0, given a shape tuple (e.g. `torch.zeros((2, 3))`)
3. **ones(shape):** Constructs tensors with all elements set to 1, given a shape tuple (e.g. `torch.ones((2, 3))`)  
4. **randn/random.normal:** Creates tensors with elements drawn from standard Gaussian distribution (mean=0, std=1)

## Related Concepts/Topics
- Tensor initialization strategies
- Shape specification
- Random tensor generation for deep learning
- Framework-specific syntax differences

## References
Section 2.1.1 "Getting Started" - Tensor creation methods