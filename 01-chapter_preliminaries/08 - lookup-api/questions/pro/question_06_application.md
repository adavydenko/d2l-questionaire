# Question 6: Application - Short Answer

## **Difficulty Level:** Medium
## **Learning Objective:** Apply API exploration techniques to solve practical problems
## **Topic:** Framework Migration and API Discovery

## **Question:**
You are working on a deep learning project and need to migrate code from PyTorch to TensorFlow. You frequently use `torch.ones()` in your PyTorch code and need to find the equivalent function in TensorFlow. 

**Scenario:** You have imported TensorFlow as `tf` but are unsure about the exact function name or its parameters.

**Your task:** Describe the step-by-step process you would use to:
1. Discover the equivalent function in TensorFlow
2. Understand how to use it properly
3. Verify it works as expected

Provide the specific Python commands you would execute.

## **Sample Answer:**

**Step 1: Discover the equivalent function**
```python
# First, explore TensorFlow's array operations or general functions
dir(tf)  # Look for array-related functions
# or more specifically:
dir(tf.ones)  # If you suspect it might be tf.ones
```

**Step 2: Understand how to use it properly**
```python
# Get detailed documentation for the function
help(tf.ones)
# This will show parameters, usage, and examples
```

**Step 3: Verify it works as expected**
```python
# Test the function with simple examples
result = tf.ones([3, 4])  # Create a 3x4 tensor of ones
print(result)
# Compare with PyTorch equivalent: torch.ones(3, 4)
```

## **Key Learning Points:**
- Using `dir()` for API discovery across frameworks
- Leveraging `help()` for understanding function parameters
- Testing with simple examples to verify behavior
- Understanding parameter differences between frameworks (TensorFlow uses lists/tuples for shape)

## **Reference:** d2l.ai Chapter 2 (Preliminaries) - Section "Documentation" (lookup-api): API exploration techniques

## **Estimated Time to Answer:** 8 minutes

## **Related Concepts:**
- Cross-framework migration
- Practical API exploration
- Function parameter mapping
- Verification strategies