# Read Write - Question 2

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** Fill in the Blank  
**Difficulty Level:** Easy  
**Learning Objective:** Know the correct syntax for loading saved tensors  
**Estimated Time:** 2 minutes  

**Question Text:**
Complete the code to load a tensor that was previously saved to 'tensor.pt':

```python
import torch
loaded_tensor = torch.______(________)
```

**Correct Answer:** 
```python
loaded_tensor = torch.load('tensor.pt')
```

**Detailed Explanation:**
`torch.load()` is the complementary function to `torch.save()`. It deserializes objects that were saved using `torch.save()`. The function automatically handles the unpickling process and returns the original object. When loading tensors, it's important to ensure that the device (CPU/GPU) compatibility is maintained, which can be handled using the `map_location` parameter if needed.

**Related Concepts:** tensor deserialization, file loading, device mapping, PyTorch I/O operations

---

#