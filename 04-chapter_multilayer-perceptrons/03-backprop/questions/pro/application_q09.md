# Application Question 9: Learning Rate Scheduling Application

**Difficulty Level:** Medium  
**Learning Objective:** Apply learning rate scheduling strategies to improve training convergence  
**Format:** Multiple Choice with Justification  
**Estimated Time:** 3 minutes

## Question

You are training a deep neural network and observe the following training behavior:
- Epochs 1-50: Loss decreases rapidly from 2.5 to 0.8
- Epochs 51-100: Loss plateaus around 0.8 with minor fluctuations
- Epochs 101-150: Loss occasionally spikes but generally stays around 0.8

**Current Settings:**
- Initial learning rate: 0.01
- Optimizer: SGD with momentum
- Batch size: 32

**Task:** Choose the most appropriate learning rate scheduling strategy and justify your choice.

**Options:**
A) Exponential decay: lr = lr₀ × 0.96^(epoch/10)
B) Step decay: Reduce lr by factor of 0.5 every 25 epochs  
C) Reduce on plateau: Reduce lr by factor of 0.1 when loss plateaus for 10 epochs
D) Cosine annealing: lr = lr₀ × (1 + cos(π × epoch/150))/2

## Answer

**Correct Answer:** C) Reduce on plateau

## Explanation

**Analysis of Training Behavior:**
1. **Rapid Initial Progress:** High learning rate is effective early in training
2. **Plateau Phase:** Loss stagnation suggests learning rate may be too high for fine-tuning
3. **Occasional Spikes:** Indicates overshooting optimal minima

**Why Option C is Best:**
- **Adaptive Response:** Only reduces learning rate when actually needed
- **Plateau Detection:** Directly addresses observed stagnation behavior
- **Conservative Approach:** Preserves high learning rate until plateau is confirmed
- **Fine-tuning Capability:** Lower learning rate enables precise optimization

**Why Other Options Are Less Suitable:**
- **A (Exponential):** Too aggressive, may reduce learning rate unnecessarily early
- **B (Step):** Fixed schedule ignores actual training progress
- **D (Cosine):** Designed for fixed training duration, doesn't adapt to convergence

**Implementation Strategy:**
```python
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, 
                             patience=10, verbose=True)
```

## Related Concepts

- Learning rate scheduling
- Optimization convergence
- Adaptive training
- Plateau detection