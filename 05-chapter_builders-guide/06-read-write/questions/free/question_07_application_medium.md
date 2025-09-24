# Question 7: Application (Medium)

**Question Type:** Short Answer - Practical Problem  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to design checkpointing strategy for long training processes  
**Estimated Time:** 4 minutes

## Question:
You are training a large language model that takes 48 hours to complete. The training process is prone to interruptions due to system maintenance and hardware failures. Design a checkpointing strategy that includes:

1. What information should be saved in each checkpoint
2. How frequently checkpoints should be created
3. How to resume training from a checkpoint
4. How to manage disk space with multiple checkpoints

Provide a basic code structure for implementing this strategy.

## Expected Answer:

**1. Information to Save in Each Checkpoint:**
- Model parameters (`model.state_dict()`)
- Optimizer state (`optimizer.state_dict()`)
- Current epoch number
- Current loss value
- Learning rate schedule state
- Random number generator states for reproducibility

**2. Checkpoint Frequency:**
- Every epoch completion (minimum)
- Every N training steps for very long epochs
- After significant loss improvements
- Before scheduled maintenance windows

**3. Resuming Training:**
```python
def save_checkpoint(model, optimizer, epoch, loss, filepath):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'random_state': torch.get_rng_state()
    }
    torch.save(checkpoint, filepath)

def load_checkpoint(model, optimizer, filepath):
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    torch.set_rng_state(checkpoint['random_state'])
    return model, optimizer, epoch, loss

# Training loop with checkpointing
for epoch in range(start_epoch, num_epochs):
    # Training code here...
    
    if epoch % checkpoint_interval == 0:
        save_checkpoint(model, optimizer, epoch, current_loss, 
                       f'checkpoint_epoch_{epoch}.pth')
```

**4. Disk Space Management:**
- Keep only last N checkpoints (e.g., 3-5)
- Save "best model" checkpoint separately
- Use checkpoint rotation system
- Compress older checkpoints if needed

```python
def manage_checkpoints(checkpoint_dir, max_checkpoints=3):
    checkpoints = sorted(glob.glob(f'{checkpoint_dir}/checkpoint_*.pth'))
    if len(checkpoints) > max_checkpoints:
        for old_checkpoint in checkpoints[:-max_checkpoints]:
            os.remove(old_checkpoint)
```

## Related Concepts/Topics:
- Long-running training strategies
- Fault tolerance in ML systems
- State management
- Production ML workflows

## Reference to Material:
Expands on chapter's mention of "periodically save intermediate results (checkpointing) during long training processes to prevent data loss."