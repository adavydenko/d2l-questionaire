# Question 4: Application (Medium)

## Question Type: Short Answer with Scenario
**Difficulty Level:** Medium  
**Learning Objective:** Apply device management concepts to solve practical problems

## Question Text:
You are working on a deep learning project with a system that has 3 GPUs available. You want to create a helper function that attempts to use GPU 2, but falls back to CPU if GPU 2 is not available. 

Based on the framework patterns discussed in class, write the logic for this function in PyTorch and explain what happens if:
a) GPU 2 is available
b) Only 2 GPUs are available (GPU 0 and GPU 1)
c) No GPUs are available

## Correct Answer:
```python
def try_gpu2_or_cpu():
    if torch.cuda.device_count() > 2:  # Check if at least 3 GPUs (index 0,1,2)
        return torch.device('cuda:2')
    else:
        return torch.device('cpu')
```

**Scenarios:**
a) **GPU 2 available**: Function returns `torch.device('cuda:2')`, tensors/models will use the third GPU
b) **Only 2 GPUs available**: Function returns `torch.device('cpu')` since GPU index 2 doesn't exist
c) **No GPUs available**: Function returns `torch.device('cpu')` as fallback

## Detailed Explanation:
This solution demonstrates practical device management:
- `torch.cuda.device_count()` returns the total number of available GPUs
- GPU indexing starts at 0, so GPU 2 requires at least 3 total GPUs
- The fallback mechanism ensures code doesn't crash when requested GPU is unavailable
- This pattern is similar to the `try_gpu(i=0)` helper function mentioned in the material

**Alternative approaches** could include exception handling:
```python
def try_gpu2_or_cpu():
    try:
        if torch.cuda.is_available() and torch.cuda.device_count() > 2:
            return torch.device('cuda:2')
    except:
        pass
    return torch.device('cpu')
```

## Estimated Time to Answer: 8-10 minutes

## Related Concepts/Topics:
- Device management
- GPU indexing
- Fallback mechanisms
- PyTorch device API
- Error handling in GPU code
