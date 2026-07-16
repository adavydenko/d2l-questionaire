# Custom Layer - Question 4

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 4: Application (Medium)

**Question Type:** Scenario-based Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Apply knowledge of parameter management in designing custom layers  
**Estimated Time:** 6 minutes  
**Related Concepts:** Parameter initialization, nn.Parameter, parameter registration, memory management

### Question Text:
You are implementing a custom attention layer that needs to learn three transformation matrices: Query (Q), Key (K), and Value (V), each with dimensions (input_dim, hidden_dim). Additionally, the layer applies a learned bias vector of size (hidden_dim,) to each transformation. Which of the following implementations correctly manages the parameters?

> **Note:** This is a single-best-answer multiple-choice question. Four answer options (A through D) are provided below. Select exactly one.

**Answer Options:**

**A)**
```python
def __init__(self, input_dim, hidden_dim):
    super().__init__()
    self.Q = torch.randn(input_dim, hidden_dim)
    self.K = torch.randn(input_dim, hidden_dim) 
    self.V = torch.randn(input_dim, hidden_dim)
    self.bias = torch.randn(hidden_dim)
```

**B)**
```python
def __init__(self, input_dim, hidden_dim):
    super().__init__()
    self.Q = nn.Parameter(torch.randn(input_dim, hidden_dim))
    self.K = nn.Parameter(torch.randn(input_dim, hidden_dim))
    self.V = nn.Parameter(torch.randn(input_dim, hidden_dim))
    self.bias = nn.Parameter(torch.randn(hidden_dim))
```

**C)**
```python
def __init__(self, input_dim, hidden_dim):
    super().__init__()
    self.register_parameter('Q', torch.randn(input_dim, hidden_dim))
    self.register_parameter('K', torch.randn(input_dim, hidden_dim))
    self.register_parameter('V', torch.randn(input_dim, hidden_dim))
    self.register_parameter('bias', torch.randn(hidden_dim))
```

**D)**
```python
def __init__(self, input_dim, hidden_dim):
    super().__init__()
    self.linear_qkv = nn.Linear(input_dim, 3 * hidden_dim)
    self.bias = torch.randn(hidden_dim, requires_grad=True)
```

**Correct Answer:** B

**Detailed Explanation:**
Option B is correct because it properly wraps tensors with nn.Parameter(), which automatically registers them as learnable parameters with the module. nn.Parameter is a subclass of torch.Tensor that signals to PyTorch that these tensors should be considered model parameters.

**Why other options are incorrect:**

- **Option A**: Creates regular tensors that won't be registered as parameters. Optimizers won't find them, and they won't be saved in state dictionaries. They also won't be moved when calling .cuda() or .to(device).

- **Option C**: Has incorrect syntax. register_parameter() expects the second argument to be a Parameter object or None, not a raw tensor. The correct usage would be `self.register_parameter('Q', nn.Parameter(torch.randn(...)))`.

- **Option D**: While the nn.Linear layer is properly defined, the bias tensor is created as a regular tensor with requires_grad=True, which won't be properly registered as a parameter of the module. This approach also doesn't clearly separate Q, K, V transformations as specified in the requirements.

Option B ensures all parameters are properly tracked, will be included in optimization, saved/loaded correctly, and moved between devices appropriately.

---
