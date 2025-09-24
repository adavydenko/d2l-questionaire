# Question 3: Application Question

## Question Details
- **Question Number**: 3
- **Type**: Scenario-Based Problem Solving
- **Difficulty Level**: Medium
- **Learning Objective**: Test ability to apply module concepts to create custom architectures
- **Estimated Time**: 8 minutes

## Question

You are tasked with creating a custom neural network module for image classification that has the following requirements:

1. Two hidden layers with 512 and 256 units respectively
2. ReLU activation after each hidden layer
3. A final output layer with 10 units (for 10 classes)
4. Dropout with probability 0.3 after the first hidden layer
5. The module should be reusable and follow framework best practices

Which of the following PyTorch implementations correctly satisfies all requirements?

**Option A**:
```python
class CustomClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden1 = nn.LazyLinear(512)
        self.hidden2 = nn.LazyLinear(256)
        self.output = nn.LazyLinear(10)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, X):
        X = F.relu(self.hidden1(X))
        X = self.dropout(X)
        X = F.relu(self.hidden2(X))
        return self.output(X)
```

**Option B**:
```python
class CustomClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LazyLinear(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.LazyLinear(256),
            nn.ReLU(),
            nn.LazyLinear(10)
        )
    
    def forward(self, X):
        return self.net(X)
```

**Option C**:
```python
class CustomClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.LazyLinear(512), nn.LazyLinear(256), nn.LazyLinear(10)]
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, X):
        X = F.relu(self.layers[0](X))
        X = self.dropout(X)
        X = F.relu(self.layers[1](X))
        return self.layers[2](X)
```

## Answer
**Correct Answer**: Both A and B are correct implementations (A and B)

## Detailed Explanation

**Option A - Correct**:
- ✅ Properly inherits from `nn.Module`
- ✅ Calls `super().__init__()` for proper initialization
- ✅ Defines all layers as instance attributes (registered as parameters)
- ✅ Implements correct forward pass with proper activation and dropout placement
- ✅ Uses `LazyLinear` for automatic input size inference
- ✅ Follows the manual layer composition approach

**Option B - Also Correct**:
- ✅ Uses `nn.Sequential` for clean, readable implementation
- ✅ Maintains the same computational flow as Option A
- ✅ All requirements are satisfied in the correct order
- ✅ More concise and arguably more readable

**Option C - Incorrect**:
- ❌ **Critical Error**: Uses Python list `self.layers = [...]` instead of proper module registration
- ❌ Layers stored in a regular list are not registered as module parameters
- ❌ Framework won't track these layers for gradient computation or device movement
- ❌ Parameters won't be included in `model.parameters()` calls

**Key Learning Points**:
1. **Parameter Registration**: Layers must be assigned as instance attributes or added through framework methods
2. **Sequential vs. Manual**: Both approaches are valid - Sequential for simple chains, manual for complex logic
3. **LazyLinear Usage**: Allows input size inference, reducing specification burden

## Related Concepts
- Module parameter registration
- Sequential composition patterns
- Activation function placement
- Regularization techniques (Dropout)
- Framework best practices

## Real-world Application
This pattern is fundamental in building production models where code maintainability and parameter management are crucial for model deployment and fine-tuning.