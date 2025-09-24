# Question 6: Framework Conversion Analysis

**Question Type:** Scenario-based Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of tensor conversion process and framework differences  
**Estimated Time:** 4 minutes  

## Question:
You have preprocessed your pandas DataFrame and now need to convert it to tensors for different deep learning frameworks. Which of the following statements about the conversion process is MOST accurate?

A) All frameworks (PyTorch, TensorFlow, JAX, MXNet) require identical conversion code
B) The `to_numpy()` method is used as an intermediate step before framework-specific tensor creation
C) Categorical columns can be directly converted to tensors without preprocessing
D) Missing values (NaN) can remain in the data when converting to tensors

## Correct Answer:
B) The `to_numpy()` method is used as an intermediate step before framework-specific tensor creation

## Detailed Explanation:
**Correct Answer (B):** The conversion process consistently uses `to_numpy(dtype=float)` as an intermediate step to convert the pandas DataFrame to a NumPy array, which is then wrapped by each framework's tensor constructor.

**Framework conversion patterns shown:**
- PyTorch: `torch.tensor(inputs.to_numpy(dtype=float))`
- TensorFlow: `tf.constant(inputs.to_numpy(dtype=float))`
- JAX: `jnp.array(inputs.to_numpy(dtype=float))`
- MXNet: `np.array(inputs.to_numpy(dtype=float))`

**Why other options are incorrect:**
- A) Each framework has different tensor creation functions (torch.tensor, tf.constant, jnp.array, np.array)
- C) Categorical columns must be preprocessed (one-hot encoded) before tensor conversion
- D) Missing values must be handled (imputed or encoded) before tensor conversion, as tensors cannot contain NaN values in most frameworks

**Reference to Material:** Section 2.2.3 shows the conversion examples for all four frameworks, each using `to_numpy(dtype=float)` before the framework-specific tensor creation.

## Related Concepts/Topics:
- Deep learning framework integration
- NumPy as common intermediate format
- Data type consistency
- Tensor data structures