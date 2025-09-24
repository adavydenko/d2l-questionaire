# Question 6: Application (Medium)

**Question Type:** Multiple Choice with Scenario  
**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of cross-framework compatibility and file format considerations  
**Estimated Time:** 3 minutes

## Question:
You have been working on a deep learning project using PyTorch and have saved several tensors using `torch.save()`. Your colleague needs to use this data in a TensorFlow project. What is the most appropriate approach to share this data between frameworks?

A) Directly load PyTorch files using `tf.load()` function  
B) Convert tensors to NumPy arrays and save using `np.save()`, then load in TensorFlow  
C) Use a universal deep learning format like ONNX for tensor storage  
D) Re-create the tensors manually in TensorFlow by copying values  

## Correct Answer:
B) Convert tensors to NumPy arrays and save using `np.save()`, then load in TensorFlow

## Detailed Explanation:

**Correct Answer (B):** NumPy provides the most compatible intermediate format:

```python
# PyTorch side - saving
tensor_pytorch = torch.randn(10, 5)
numpy_array = tensor_pytorch.detach().numpy()
np.save('shared_data.npy', numpy_array)

# TensorFlow side - loading
import numpy as np
import tensorflow as tf
loaded_array = np.load('shared_data.npy')
tensor_tensorflow = tf.constant(loaded_array)
```

**Why other options are incorrect:**

**A)** `tf.load()` doesn't exist; TensorFlow cannot directly read PyTorch's proprietary format

**C)** ONNX is primarily for model architectures, not general tensor storage; overkill for simple data sharing

**D)** Manual recreation is inefficient and error-prone for large datasets

**Alternative Good Approach:**
Using standard formats like HDF5 or CSV for structured data sharing, depending on data characteristics.

**Best Practices for Cross-Framework Data Sharing:**
- Use NumPy as intermediate format for numerical arrays
- Consider HDF5 for complex structured data
- Document data shapes and types for receiving framework
- Verify data integrity after conversion

## Related Concepts/Topics:
- Framework interoperability
- Data format standardization
- NumPy as universal array interface
- Cross-platform data sharing

## Reference to Material:
Builds on chapter's framework-specific examples and the note that TensorFlow examples use `np.save()` for tensor persistence.