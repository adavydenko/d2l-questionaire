# Read Write - Question 6

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Understand checkpoint saving strategies for training  
**Estimated Time:** 4 minutes  

**Question Text:**
When saving training checkpoints that need to resume training later, which information should be included? Select **all** options that apply from the list below. Your answer must be a subset of {A, B, C, D, E, F}.

**Answer Options:**
A) Model state dictionary
B) Optimizer state dictionary  
C) Current epoch number
D) Training loss history
E) Learning rate scheduler state
F) Random number generator states (e.g., `torch.get_rng_state()`)

**Correct Answer:** A, B, C, E, F (all except D)

**Detailed Explanation:**
For complete training resumption, you need:

**Essential Components:**
- **Model state dictionary (A)**: Contains all learnable parameters
- **Optimizer state dictionary (B)**: Contains optimizer's internal state (momentum, running averages, etc.)
- **Current epoch number (C)**: To know where to resume training
- **Learning rate scheduler state (E)**: To maintain the correct learning rate schedule
- **Random number generator states (F)**: For reproducible data shuffling and dropout

**Optional Component:**
- **Training loss history (D)**: Useful for monitoring but not essential for resumption

**Example Checkpoint:**
```python
checkpoint = {
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'epoch': epoch,
    'scheduler_state_dict': scheduler.state_dict(),
    'rng_state': torch.get_rng_state()
}
torch.save(checkpoint, 'checkpoint.pt')
```

**Related Concepts:** checkpointing, training resumption, optimizer states, reproducibility

---

#
