# Question 5: Application (Medium)

## Question Type: Code Analysis and Debugging
## Difficulty Level: Medium
## Learning Objective: Understand forward pass implementation and identify common errors
## Estimated Time: 6-8 minutes

## Question:
A student attempted to implement the forward pass for an MLP but made several errors. Analyze the following code and identify all issues. Assume input `X` arrives with shape `(batch_size, height, width)` as raw (unflattened) image data.

```python
class BuggyMLP(d2l.Classifier):
    def __init__(self, num_inputs, num_outputs, num_hiddens, lr):
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(num_hiddens, num_inputs) * 0.01)
        self.b1 = nn.Parameter(torch.zeros(num_hiddens))
        self.W2 = nn.Parameter(torch.randn(num_outputs, num_hiddens) * 0.01)
        self.b2 = nn.Parameter(torch.zeros(num_outputs))
    
    def forward(self, X):
        H = torch.matmul(X, self.W1) + self.b1
        H = torch.relu(H)
        return torch.matmul(H, self.W2) + self.b2
```

**Identify and explain each error, then provide the corrected version.**

## Correct Answer:

### Identified Errors:

**Error 1: Incorrect Weight Matrix Dimensions**
- **Issue:** `W1` is defined as `(num_hiddens, num_inputs)` but should be `(num_inputs, num_hiddens)`
- **Problem:** This causes a matrix multiplication dimension mismatch
- **Explanation:** For matrix multiplication `X @ W1`, if X has shape `(batch_size, num_inputs)`, then W1 must have shape `(num_inputs, num_hiddens)` to produce output shape `(batch_size, num_hiddens)`

**Error 2: Same Issue with W2**
- **Issue:** `W2` is defined as `(num_outputs, num_hiddens)` but should be `(num_hiddens, num_outputs)`
- **Problem:** Dimension mismatch in second matrix multiplication

**Error 3: Missing Input Reshaping**
- **Issue:** No reshaping of input `X` from 2D image format to flat vector
- **Problem:** For image data, input comes as `(batch_size, height, width)` but needs to be `(batch_size, num_inputs)`
- **Solution:** Add `X = X.reshape((-1, self.num_inputs))`

**Best Practice: Missing Hyperparameter Saving**
- **Issue:** No `self.save_hyperparameters()` call
- **Note:** This is not a runtime bug, but omitting it means the d2l framework will not automatically store constructor arguments as instance attributes (e.g., `self.num_inputs`), which is required for the input-reshaping fix in Error 3 to work correctly

### Corrected Version:
```python
class CorrectedMLP(d2l.Classifier):
    def __init__(self, num_inputs, num_outputs, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()  # Best practice: saves args as attributes
        self.num_inputs = num_inputs  # Required for reshaping in forward()
        # Fix 1 & 2: Correct weight matrix dimensions
        self.W1 = nn.Parameter(torch.randn(num_inputs, num_hiddens) * 0.01)
        self.b1 = nn.Parameter(torch.zeros(num_hiddens))
        self.W2 = nn.Parameter(torch.randn(num_hiddens, num_outputs) * 0.01)
        self.b2 = nn.Parameter(torch.zeros(num_outputs))
    
    def forward(self, X):
        X = X.reshape((-1, self.num_inputs))  # Fix 3: Reshape input
        H = torch.matmul(X, self.W1) + self.b1
        H = torch.relu(H)
        return torch.matmul(H, self.W2) + self.b2
```

## Related Concepts:
- Matrix multiplication dimensions
- Tensor reshaping
- Neural network architecture
- Debugging deep learning models

## Reference to Material:
Correct implementation patterns shown in sections 5.2.1.1 and 5.2.1.2 of the chapter.