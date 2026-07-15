# Question 7: Application - Problem Solving

## **Difficulty Level:** Medium
## **Learning Objective:** Apply documentation tools to debug and understand unfamiliar code
## **Topic:** Code Understanding and Debugging

## **Question:**
You encounter the following code snippet in a colleague's PyTorch project, but you're unfamiliar with some of the functions used:

```python
import torch.distributions as dist

# Create some distribution object
prob_dist = dist.Bernoulli(probs=0.3)
samples = prob_dist.sample((1000,))
```

**Your task:** 
1. What specific commands would you use to understand what `dist.Bernoulli` does?
2. How would you discover what other distribution types are available in `torch.distributions`?
3. What approach would you take to understand the `sample()` method and its parameters?
4. In a Jupyter notebook, how could you quickly view both documentation and source code for the `Bernoulli` class?

Provide the exact Python commands for each step.

## **Sample Answer:**

**1. Understanding `dist.Bernoulli`:**
```python
help(dist.Bernoulli)
# This provides comprehensive documentation about the Bernoulli distribution class,
# its parameters, methods, and usage examples
```

**2. Discovering other distribution types:**
```python
dir(dist)
# This lists all available distributions in torch.distributions module
# You'll see options like Normal, Uniform, Categorical, etc.
```

**3. Understanding the `sample()` method:**
```python
# First create an instance to explore its methods
prob_dist = dist.Bernoulli(probs=0.3)
help(prob_dist.sample)
# or
help(dist.Bernoulli.sample)
```

**4. Jupyter notebook quick access:**
```python
# For documentation:
dist.Bernoulli?

# For documentation AND source code:
dist.Bernoulli??
```

## **Expected Understanding:**
Students should recognize that:
- `Bernoulli` creates a probability distribution for binary outcomes
- The `sample()` method generates random samples from the distribution
- The `(1000,)` parameter specifies the shape of samples to generate
- Jupyter shortcuts provide quick access to documentation and source code

## **Reference:** d2l.ai Chapter 2 Preliminaries - Section on Documentation and API Lookup

## **Estimated Time to Answer:** 10 minutes

## **Related Concepts:**
- Code comprehension strategies
- PyTorch distributions module
- Method exploration
- Interactive debugging