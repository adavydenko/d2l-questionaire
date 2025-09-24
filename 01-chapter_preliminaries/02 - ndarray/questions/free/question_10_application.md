# Question 10: Aggregation and Statistical Operations

**Question Type:** Applied Problem-solving  
**Difficulty Level:** Medium  
**Learning Objective:** Students can apply tensor aggregation operations to compute meaningful statistics  
**Estimated Time:** 6 minutes  

## Question Text

You are analyzing student performance data stored in a tensor. The tensor `scores` has shape (100, 5, 3) representing:
- 100 students
- 5 subjects (Math, Science, English, History, Art)
- 3 test scores per subject

Using tensor operations (not loops), write expressions to compute:

**Part A:** The overall average score across all students, subjects, and tests  
**Part B:** The average score per subject (resulting in shape (5,))  
**Part C:** Each student's overall average score (resulting in shape (100,))  
**Part D:** The subject with the highest average score  

## Expected Answer

**Part A: Overall average score**
```python
overall_average = scores.sum() / scores.numel()
# OR equivalently:
overall_average = scores.mean()
```

**Part B: Average score per subject**
```python
subject_averages = scores.mean(dim=(0, 2))  # Average over students and tests
# OR:
subject_averages = scores.sum(dim=(0, 2)) / (scores.shape[0] * scores.shape[2])
```

**Part C: Each student's overall average**
```python
student_averages = scores.mean(dim=(1, 2))  # Average over subjects and tests
# OR:
student_averages = scores.sum(dim=(1, 2)) / (scores.shape[1] * scores.shape[2])
```

**Part D: Subject with highest average score**
```python
subject_averages = scores.mean(dim=(0, 2))
best_subject_index = subject_averages.argmax()
# OR to get the actual average value:
highest_avg = subject_averages.max()
```

## Detailed Explanation

**Key Concepts Applied:**

1. **Total aggregation:** `.sum()` with `.numel()` or `.mean()` for overall statistics
2. **Selective aggregation:** Using `dim` parameter to specify which axes to aggregate over
3. **Shape preservation:** Understanding how aggregation changes tensor dimensions
4. **Multiple dimension specification:** Using tuples like `(0, 2)` to aggregate over multiple axes

**Dimension Analysis:**
- Original shape: (100, 5, 3)
- `mean(dim=(0, 2))`: Removes dimensions 0 and 2, keeps dimension 1 → shape (5,)
- `mean(dim=(1, 2))`: Removes dimensions 1 and 2, keeps dimension 0 → shape (100,)
- `mean()` with no dim: Reduces to scalar

**Alternative Approaches:**
You could also reshape and then aggregate:
```python
# For overall average:
overall_avg = scores.reshape(-1).mean()

# For student averages:
student_avg = scores.reshape(100, -1).mean(dim=1)
```

**Real-world Applications:**
- Educational data analysis
- Performance metrics in machine learning
- Batch statistics computation in neural networks

## Related Concepts/Topics
- Tensor aggregation functions
- Dimension-specific operations
- Statistical analysis with tensors
- Shape manipulation through aggregation
- Multi-dimensional data analysis

## References
Section 2.1.3 "Operations" - Aggregation operations and tensor summation