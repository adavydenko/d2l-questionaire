# Question 5 - Application (Medium)

## **Question Type:** Scenario-based Problem Solving
## **Difficulty Level:** Medium
## **Learning Objective:** Test ability to apply parameter access knowledge for debugging and model analysis
## **Estimated Time:** 8 minutes

---

## **Question:**
You are debugging a PyTorch neural network that has been training for several epochs, but the loss is not decreasing as expected. You suspect that some layers might not be learning (i.e., their parameters are not being updated).

**Scenario:** You have a model `net` with the following structure:
```python
net = nn.Sequential(
    nn.Linear(10, 20),  # Layer 0
    nn.ReLU(),          # Layer 1  
    nn.Linear(20, 5),   # Layer 2
    nn.ReLU(),          # Layer 3
    nn.Linear(5, 1)     # Layer 4
)
```

**Task:** Write a Python code snippet that would help you identify which layers are not learning by checking if their gradients are being computed and if their parameters are changing over time. Your solution should:
1. Access the gradients of all trainable layers
2. Print the gradient norms for each layer
3. Provide a way to compare parameter values before and after a training step

---

## **Sample Solution:**

```python
# Step 1: Check gradient norms after backpropagation
def check_gradients(model):
    print("Gradient norms for each layer:")
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            print(f"{name}: {grad_norm:.6f}")
        else:
            print(f"{name}: No gradient computed")

# Step 2: Monitor parameter changes
def save_parameters(model):
    return {name: param.data.clone() for name, param in model.named_parameters()}

def compare_parameters(model, old_params):
    print("Parameter change norms:")
    for name, param in model.named_parameters():
        if name in old_params:
            change_norm = (param.data - old_params[name]).norm().item()
            print(f"{name}: {change_norm:.6f}")

# Usage during debugging:
# Before training step
old_params = save_parameters(net)

# Training step (forward, loss, backward, optimizer step)
# ... training code ...

# After training step
check_gradients(net)
compare_parameters(net, old_params)
```

## **Detailed Explanation:**

**Key Concepts Applied:**
1. **Parameter Access:** Using `named_parameters()` to iterate through all model parameters
2. **Gradient Checking:** Accessing `.grad` attribute to verify gradient computation
3. **Parameter Monitoring:** Cloning parameter data to track changes over time
4. **Debugging Strategy:** Systematic approach to identify non-learning layers

**What This Reveals:**
- Layers with zero or very small gradient norms might indicate vanishing gradients
- Layers with no gradients (`None`) might not be properly connected to the loss
- Layers with zero parameter change despite non-zero gradients might indicate optimizer issues

**Real-world Application:** This debugging approach is commonly used in practice to identify issues like vanishing gradients, frozen layers, or optimizer configuration problems.

---

## **Related Concepts:**
- Model debugging techniques
- Gradient flow analysis
- Parameter update monitoring
- Training diagnostics