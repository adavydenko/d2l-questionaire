# Question 6 - Application (Medium)

## **Question Details**
- **Question Number:** 6
- **Question Type:** Scenario-based Multiple Choice
- **Difficulty Level:** Medium
- **Learning Objective:** Apply tensor conversion knowledge to different deep learning frameworks
- **Estimated Time:** 3 minutes

## **Question Text**
A data scientist has preprocessed their dataset using pandas and now has clean numerical data in a DataFrame called `processed_data` with features and a Series called `labels` with targets. They need to convert this data for use with different deep learning frameworks. 

Given the following scenarios, which conversion approach would be most appropriate?

**Scenario A:** Working with PyTorch for a computer vision project
**Scenario B:** Using TensorFlow for a production deployment
**Scenario C:** Experimenting with JAX for research purposes

Match each scenario with the correct conversion code:

1. `X = tf.constant(processed_data.to_numpy(dtype=float)); y = tf.constant(labels.to_numpy(dtype=float))`
2. `X = torch.tensor(processed_data.to_numpy(dtype=float)); y = torch.tensor(labels.to_numpy(dtype=float))`
3. `X = jnp.array(processed_data.to_numpy(dtype=float)); y = jnp.array(labels.to_numpy(dtype=float))`

A) A-2, B-1, C-3
B) A-1, B-2, C-3
C) A-3, B-2, C-1
D) A-2, B-3, C-1

## **Answer**
**Correct Answer:** A) A-2, B-1, C-3

## **Detailed Explanation**
**Correct Answer (A):**
- **Scenario A (PyTorch) → Code 2:** `torch.tensor()` is the correct PyTorch function for creating tensors
- **Scenario B (TensorFlow) → Code 1:** `tf.constant()` is the TensorFlow function for creating constant tensors
- **Scenario C (JAX) → Code 3:** `jnp.array()` (JAX NumPy) is the JAX function for creating arrays

The tutorial demonstrates all three approaches:
- PyTorch: `X = torch.tensor(inputs.to_numpy(dtype=float))`
- TensorFlow: `X = tf.constant(inputs.to_numpy(dtype=float))`
- JAX: `X = jnp.array(inputs.to_numpy(dtype=float))`

**Key Pattern:** All frameworks follow the same two-step process:
1. Convert pandas DataFrame/Series to NumPy with `.to_numpy(dtype=float)`
2. Convert NumPy array to framework-specific tensor format

**Why other options are incorrect:**
Each framework has its own specific tensor creation function, and mixing these up would cause import errors or type mismatches.

## **Related Concepts/Topics**
- Deep learning frameworks
- Tensor data structures
- NumPy as intermediate format
- Data type conversion
- Cross-platform compatibility

## **Industry Application**
Different teams often use different frameworks, so understanding multi-framework data conversion is valuable for collaborative projects and model portability.