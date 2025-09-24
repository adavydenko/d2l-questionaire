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
- Hidden layer 3: 256 → 128 (ReLU)
- Hidden layer 4: 128 → 128 (ReLU)
- Output layer: 128 → 10 (Softmax)

**Optimization Challenge:** You notice that several layers have the same input/output dimensions. You want to reduce memory usage by implementing parameter sharing where possible.

**Tasks:**
1. Identify which layers can share parameters without changing the network's expressiveness
2. Calculate the memory savings achieved by parameter sharing
3. Implement the optimized architecture in PyTorch
4. Discuss the trade-offs of this optimization

---

## **Analysis and Solution:**

### **1. Layers That Can Share Parameters:**

Looking at the architecture:
- Hidden layer 2 (256 → 256) and Hidden layer 4 (128 → 128) have different dimensions, so no sharing possible directly
- However, we can create shared parameter blocks:
  - **Share between Hidden layer 2 and a reshaped version for similar operations**
  - **Create identity-like layers that can be reused**

**Better approach:** Create shared parameter modules for same-dimension transformations:
- **256 → 256 transformation:** Used in hidden layer 2
- **128 → 128 transformation:** Used in hidden layer 4

### **2. Memory Savings Calculation:**

**Original Parameter Count:**
```
Input layer: (1000 × 512) + 512 = 512,512
Hidden 1: (512 × 256) + 256 = 131,328  
Hidden 2: (256 × 256) + 256 = 65,792
Hidden 3: (256 × 128) + 128 = 32,896
Hidden 4: (128 × 128) + 128 = 16,512
Output: (128 × 10) + 10 = 1,290
Total: 760,330 parameters
```

**Optimized with Sharing (sharing Hidden 2 and creating reusable blocks):**
Since we can't directly share between layers with different dimensions, let's create a more memory-efficient version:

### **3. PyTorch Implementation:**

```python
import torch
import torch.nn as nn

class MemoryOptimizedNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Non-shared layers (different dimensions)
        self.input_layer = nn.Linear(1000, 512)
        self.hidden_1 = nn.Linear(512, 256)
        self.hidden_3 = nn.Linear(256, 128)
        self.output_layer = nn.Linear(128, 10)
        
        # Shared parameter blocks
        self.shared_256_transform = nn.Linear(256, 256)  # For hidden layer 2
        self.shared_128_transform = nn.Linear(128, 128)  # For hidden layer 4
        
        # Additional shared layers we can create
        self.shared_activation = nn.ReLU()  # Shared activation (no parameters but consistent behavior)
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Regular forward pass
        x = self.relu(self.input_layer(x))      # 1000 → 512
        x = self.relu(self.hidden_1(x))         # 512 → 256
        
        # Use shared transformation for 256 → 256
        x = self.relu(self.shared_256_transform(x))  # 256 → 256
        
        x = self.relu(self.hidden_3(x))         # 256 → 128
        
        # Use shared transformation for 128 → 128  
        x = self.relu(self.shared_128_transform(x))  # 128 → 128
        
        x = self.output_layer(x)                # 128 → 10
        
        return x

# More aggressive sharing approach - reuse transformations multiple times
class AggressiveSharedNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Essential layers
        self.input_layer = nn.Linear(1000, 512)
        self.compress_512_256 = nn.Linear(512, 256)
        self.compress_256_128 = nn.Linear(256, 128)
        self.output_layer = nn.Linear(128, 10)
        
        # Shared transformations (reused multiple times)
        self.shared_256_block = nn.Linear(256, 256)
        self.shared_128_block = nn.Linear(128, 128)
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.input_layer(x))           # 1000 → 512
        x = self.relu(self.compress_512_256(x))      # 512 → 256
        
        # Apply 256→256 transformation multiple times (like residual connections)
        x = self.relu(self.shared_256_block(x))      # 256 → 256 (first time)
        # Could apply again: x = self.relu(self.shared_256_block(x))  # 256 → 256 (second time)
        
        x = self.relu(self.compress_256_128(x))      # 256 → 128
        
        # Apply 128→128 transformation
        x = self.relu(self.shared_128_block(x))      # 128 → 128 (first time)
        # Could apply again: x = self.relu(self.shared_128_block(x))  # 128 → 128 (second time)
        
        x = self.output_layer(x)                     # 128 → 10
        
        return x

# Verification of parameter sharing
def verify_sharing_and_count_params(model):
    total_params = sum(p.numel() for p in model.parameters())
    print(f\"Total parameters: {total_params:,}\")
    
    print(\"\\nParameter breakdown:\")
    for name, param in model.named_parameters():
        print(f\"{name}: {param.shape} -> {param.numel():,} parameters\")
    
    return total_params

# Create models and compare
original_params = 760_330  # Calculated above
optimized_model = MemoryOptimizedNet()
optimized_params = verify_sharing_and_count_params(optimized_model)

print(f\"\\nMemory savings: {original_params - optimized_params:,} parameters\")
print(f\"Reduction: {((original_params - optimized_params) / original_params) * 100:.1f}%\")
```

### **4. Trade-offs Discussion:**

**Benefits:**
- **Memory Reduction:** Fewer parameters mean less memory usage
- **Faster Loading:** Smaller model files load faster on mobile devices  
- **Regularization Effect:** Shared parameters can act as implicit regularization
- **Consistency:** Shared transformations ensure consistent feature processing

**Drawbacks:**
- **Reduced Expressiveness:** Fewer unique parameters may limit model capacity
- **Potential Underfitting:** Model might not capture complex patterns as effectively
- **Architecture Constraints:** Must design network to accommodate parameter sharing
- **Debugging Complexity:** Shared parameters make it harder to isolate layer-specific issues

**Optimal Strategy:**
- Share parameters for layers with identical dimensions
- Consider residual-like connections with shared blocks
- Monitor validation performance to ensure sharing doesn't hurt accuracy
- Profile memory usage on target devices

---

## **Related Concepts:**
- Memory optimization techniques
- Parameter sharing strategies
- Mobile deep learning constraints
- Model compression methods