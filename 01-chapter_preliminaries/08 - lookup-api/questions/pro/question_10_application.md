# Question 10: Application - Framework Comparison

## **Difficulty Level:** Medium
## **Learning Objective:** Apply API exploration to compare equivalent functions across frameworks
## **Topic:** Cross-Framework Function Analysis

## **Question:**
**Scenario:** Your research group uses multiple deep learning frameworks. You need to create a reference guide comparing the `ones` function across PyTorch, TensorFlow, and JAX for your team.

**Your task:** Using only the API exploration techniques from the chapter (no external searches), complete the comparison table below. Note: for the purposes of this question, assume a standard JAX installation where JAX's 64-bit mode is **not** enabled (i.e., `jax.config.x64` is `False`), so JAX defaults to `float32` just like PyTorch and TensorFlow.

| Framework | Function Call | Shape Parameter | dtype Parameter | Default dtype |
|-----------|---------------|-----------------|-----------------|---------------|
| PyTorch   | torch.ones()  | ?               | ?               | ?             |
| TensorFlow| ?             | ?               | ?               | ?             |
| JAX       | ?             | ?               | ?               | ?             |

**Questions:**
1. What specific commands would you use to gather this information for each framework?
2. What key differences in parameter naming or behavior would you highlight for your team?
3. How would you verify that all three functions produce equivalent results?

## **Sample Answer:**

**1. Commands to gather information:**
```python
# For PyTorch:
help(torch.ones)

# For TensorFlow:
import tensorflow as tf
help(tf.ones)

# For JAX:
import jax.numpy as jnp
help(jnp.ones)
```

**2. Completed comparison table:**
| Framework | Function Call | Shape Parameter | dtype Parameter | Default dtype |
|-----------|---------------|-----------------|-----------------|---------------|
| PyTorch   | torch.ones()  | size (int...)   | dtype           | torch.float32 |
| TensorFlow| tf.ones()     | shape (list)    | dtype           | tf.float32    |
| JAX       | jnp.ones()    | shape (tuple)   | dtype           | float32       |

**3. Key differences to highlight:**
- **Shape parameter format:** PyTorch uses variable arguments, TensorFlow uses lists, JAX uses tuples
- **Default dtype:** All three default to float32 when JAX 64-bit mode is disabled (the assumed configuration)
- **Parameter naming:** All use 'dtype' but shape parameter varies

**4. Verification approach:**
```python
# Create equivalent 2x3 tensors and compare:
pytorch_result = torch.ones(2, 3)
tf_result = tf.ones([2, 3])
jax_result = jnp.ones((2, 3))

# Convert to numpy for comparison:
print(pytorch_result.numpy())
print(tf_result.numpy())
print(jax_result)
```

## **Expected Insights:**
Students should recognize:
- Parameter naming conventions vary between frameworks
- Default behaviors differ (especially dtypes)
- Shape specification syntax is framework-specific
- Verification requires understanding output formats

## **Reference:** Chapter 2.7 Documentation - Multi-framework API exploration

## **Estimated Time to Answer:** 15 minutes

## **Related Concepts:**
- Framework interoperability
- API standardization differences
- Cross-platform development
- Documentation comparison methodology