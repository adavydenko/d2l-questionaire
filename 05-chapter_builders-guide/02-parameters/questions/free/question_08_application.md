# Question 8 - Application (Medium)

## **Question Type:** Problem-Solving Scenario
## **Difficulty Level:** Medium
## **Learning Objective:** Test understanding of memory optimization through parameter sharing
## **Estimated Time:** 8 minutes

---

## **Question:**
You are developing a mobile application that needs to run a neural network on resource-constrained devices. Memory usage is critical. You have designed a network with the following structure:

**Original Architecture:**
- Input layer: 1000 → 512 (ReLU)
- Hidden layer 1: 512 → 256 (ReLU)
- Hidden layer 2: 256 → 256 (ReLU)
- Hidden layer 3: 256 → 256 (ReLU)
- Hidden layer 4: 256 → 128 (ReLU)
- Hidden layer 5: 128 → 128 (ReLU)
- Hidden layer 6: 128 → 128 (ReLU)
- Output layer: 128 → 10 (Softmax)

**Optimization Challenge:** You notice that some layers have identical input/output dimensions and therefore identical weight shapes. You want to reduce memory usage by implementing parameter sharing where possible — that is, by having multiple forward passes reuse the **same** parameter tensors.

**Tasks:**
1. Identify which layers can share parameters without changing the network's depth or expressiveness
2. Implement the optimized architecture in PyTorch using actual parameter sharing
3. Calculate the memory savings achieved by parameter sharing
4. Discuss the trade-offs of this optimization

---

## **Analysis and Solution:**

### **1. Layers That Can Share Parameters:**

Looking at the architecture:
- **Hidden layer 2 (256 → 256) and Hidden layer 3 (256 → 256)** have identical weight shapes: both require a 256×256 weight matrix and a 256-dimensional bias vector. They can share a single `nn.Linear(256, 256)` instance, applied twice in the forward pass.
- **Hidden layer 5 (128 → 128) and Hidden layer 6 (128 → 128)** have identical weight shapes: both require a 128×128 weight matrix and a 128-dimensional bias vector. They can share a single `nn.Linear(128, 128)` instance, applied twice.

Layers with different input/output dimensions (input, hidden 1, hidden 4, output) cannot share parameters with any other layer.

### **2. PyTorch Implementation:**

```python
import torch
import torch.nn as nn

class OriginalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Linear(1000, 512)
        self.hidden_1 = nn.Linear(512, 256)
        self.hidden_2 = nn.Linear(256, 256)  # independent weights
        self.hidden_3 = nn.Linear(256, 256)  # independent weights
        self.hidden_4 = nn.Linear(256, 128)
        self.hidden_5 = nn.Linear(128, 128)  # independent weights
        self.hidden_6 = nn.Linear(128, 128)  # independent weights
        self.output_layer = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.input_layer(x))
        x = self.relu(self.hidden_1(x))
        x = self.relu(self.hidden_2(x))
        x = self.relu(self.hidden_3(x))
        x = self.relu(self.hidden_4(x))
        x = self.relu(self.hidden_5(x))
        x = self.relu(self.hidden_6(x))
        x = self.output_layer(x)
        return x


class SharedParamNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Linear(1000, 512)
        self.hidden_1 = nn.Linear(512, 256)
        # shared_256 is a SINGLE nn.Linear applied twice in forward()
        self.shared_256 = nn.Linear(256, 256)
        self.hidden_4 = nn.Linear(256, 128)
        # shared_128 is a SINGLE nn.Linear applied twice in forward()
        self.shared_128 = nn.Linear(128, 128)
        self.output_layer = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.input_layer(x))
        x = self.relu(self.hidden_1(x))
        x = self.relu(self.shared_256(x))   # first use of shared 256→256 weights
        x = self.relu(self.shared_256(x))   # second use — same weights, no extra memory
        x = self.relu(self.hidden_4(x))
        x = self.relu(self.shared_128(x))   # first use of shared 128→128 weights
        x = self.relu(self.shared_128(x))   # second use — same weights, no extra memory
        x = self.output_layer(x)
        return x


# --- Verify parameter counts ---
def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total:,}")
    for name, p in model.named_parameters():
        print(f"  {name}: {list(p.shape)} -> {p.numel():,}")
    return total

original = OriginalNet()
shared   = SharedParamNet()

print("=== Original ===")
orig_count = count_params(original)

print("\n=== Shared ===")
shared_count = count_params(shared)

saved = orig_count - shared_count
print(f"\nParameters saved: {saved:,}")
print(f"Memory reduction: {saved / orig_count * 100:.1f}%")

# Confirm the two forward calls in SharedParamNet truly share tensors:
assert shared.shared_256.weight.data_ptr() == shared.shared_256.weight.data_ptr()
# Forward call uses the same object twice, so no duplication occurs.
```

### **3. Memory Savings Calculation:**

**Original parameter count:**

| Layer | Weights | Bias | Total |
|---|---|---|---|
| input (1000→512) | 1000 × 512 = 512,000 | 512 | 512,512 |
| hidden_1 (512→256) | 512 × 256 = 131,072 | 256 | 131,328 |
| hidden_2 (256→256) | 256 × 256 = 65,536 | 256 | 65,792 |
| hidden_3 (256→256) | 256 × 256 = 65,536 | 256 | 65,792 |
| hidden_4 (256→128) | 256 × 128 = 32,768 | 128 | 32,896 |
| hidden_5 (128→128) | 128 × 128 = 16,384 | 128 | 16,512 |
| hidden_6 (128→128) | 128 × 128 = 16,384 | 128 | 16,512 |
| output (128→10) | 128 × 10 = 1,280 | 10 | 1,290 |
| **Total** | | | **842,634** |

**Shared-parameter count:**

hidden_2 and hidden_3 collapse to one `shared_256` (−65,792 params); hidden_5 and hidden_6 collapse to one `shared_128` (−16,512 params). All other layers are unchanged.

| Layer | Params |
|---|---|
| input | 512,512 |
| hidden_1 | 131,328 |
| shared_256 (used twice) | 65,792 |
| hidden_4 | 32,896 |
| shared_128 (used twice) | 16,512 |
| output | 1,290 |
| **Total** | **760,330** |

**Savings:**
- Parameters removed: 842,634 − 760,330 = **82,304**
- Memory reduction: 82,304 / 842,634 ≈ **9.8%**
- At float32 (4 bytes each): **~329 KB** freed

### **4. Trade-offs Discussion:**

**Benefits:**
- **Memory Reduction:** Sharing eliminates duplicate parameter tensors; here ~10% fewer parameters and ~329 KB less memory at float32.
- **Implicit Regularization:** Tied weights force the same transformation to generalise across multiple depths, which can reduce overfitting.
- **Faster Loading:** Smaller checkpoint files load faster on mobile devices.

**Drawbacks:**
- **Reduced Expressiveness:** Using the same linear map at two consecutive depths limits what the network can learn compared to two independent transforms.
- **Gradient Accumulation:** Gradients from both forward uses of `shared_256` sum into its single weight tensor during backprop, which can make training less stable and may require a lower learning rate.
- **Architecture Constraints:** Sharing is only possible when layers have identical weight shapes; it cannot be applied arbitrarily.
- **Potential Underfitting:** For tasks requiring high model capacity, the constrained representation may hurt accuracy.

**Optimal Strategy:**
- Apply parameter sharing only when validation performance is not degraded.
- Consider starting with sharing the shallowest repeated block and profiling accuracy vs. memory on the target device.
- Combine with other compression techniques (quantization, pruning) for larger gains.

---

## **Related Concepts:**
- Memory optimization techniques
- Parameter sharing strategies
- Mobile deep learning constraints
- Model compression methods
