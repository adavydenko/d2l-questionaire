# Question 9

**Type:** Practical Problem-Solving  
**Difficulty Level:** Medium  
**Learning Objective:** Apply debugging skills to identify and resolve common implementation issues

## Question Text

A student is implementing softmax regression and encounters the following error during training:

```
RuntimeError: Expected all tensors to be on the same device, but found at least two devices: cuda:0 and cpu!
```

Additionally, they notice that their training loss oscillates wildly and sometimes becomes NaN.

**Part A:** Identify the likely cause of the device error and provide a solution.  
**Part B:** What are three possible causes for the loss oscillation and NaN values?  
**Part C:** Propose a systematic debugging approach to isolate and fix these issues.

## Correct Answer

**Part A: Device Error**

**Likely Cause:** Model and data are on different devices (GPU vs CPU)

**Solution:**
```python
# Ensure model and data are on the same device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# In training loop:
for X, y in dataloader:
    X, y = X.to(device), y.to(device)
    # ... rest of training code
```

**Part B: Causes of Loss Oscillation and NaN Values**

1. **Learning Rate Too High:**
   - Causes large parameter updates
   - Can lead to numerical instability
   - Solution: Reduce learning rate (e.g., from 0.1 to 0.01)

2. **Numerical Instability in Softmax:**
   - Logits growing too large during training
   - Manual softmax implementation without LogSumExp trick
   - Solution: Use built-in `F.cross_entropy`, which always expects raw logits and handles numerical stability internally via the LogSumExp trick

3. **Gradient Explosion:**
   - Gradients becoming too large
   - Can be caused by poor initialization or high learning rates
   - Solution: Gradient clipping or better initialization

**Part C: Systematic Debugging Approach**

1. **Check Data and Model Devices:**
   ```python
   print(f"Model device: {next(model.parameters()).device}")
   print(f"Data device: {X.device}")
   ```

2. **Monitor Gradient Norms:**
   ```python
   total_norm = 0
   for p in model.parameters():
       param_norm = p.grad.data.norm(2)
       total_norm += param_norm.item() ** 2
   total_norm = total_norm ** (1. / 2)
   print(f"Gradient norm: {total_norm}")
   ```

3. **Validate Loss Function:**
   - Test with known inputs
   - Ensure using `F.cross_entropy` with raw logits (not softmax outputs), as it applies LogSumExp internally for stability
   - Check for NaN in logits before loss computation

4. **Learning Rate Sensitivity Analysis:**
   - Start with very small learning rate (e.g., 0.001)
   - Gradually increase until stable training is achieved

## Detailed Explanation

This question addresses common practical issues in deep learning implementation:
- **Device management** is crucial in GPU-accelerated training
- **Numerical stability** issues are common when implementing from scratch
- **Systematic debugging** skills are essential for practical ML development

**Connection to Material:** The chapter emphasizes that high-level APIs hide "potentially dangerous aspects, such as numerical stability," making systematic debugging skills important.

## Estimated Time to Answer
7 minutes

## Related Concepts/Topics
- GPU programming and device management
- Numerical stability in training
- Debugging techniques in deep learning
- Learning rate tuning
- Gradient monitoring