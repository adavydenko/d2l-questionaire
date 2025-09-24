# Question 3: Basic Implementation

**Question Type:** Fill-in-the-blank  
**Difficulty Level:** Easy  
**Learning Objective:** Test basic knowledge of custom layer implementation structure

## Question Text

Complete the following PyTorch custom layer class definition:

```python
class CenteredLayer(nn.________):
    def __init__(self):
        super().__init__()
    def ________(self, X):
        return X - X.mean()
```

**Blanks to fill:**
1. First blank: ________
2. Second blank: ________

## Correct Answer
1. **Module**
2. **forward**

## Answer Explanation

**First blank - "Module":** In PyTorch, custom layers must inherit from `nn.Module`, which is the base class for all neural network modules. This provides the essential functionality for parameter management, device placement, and integration with the PyTorch ecosystem.

**Second blank - "forward":** The `forward` method defines the forward propagation logic of the layer. This method is automatically called when you invoke the layer instance (e.g., `layer(input)`). It specifies how the input data flows through the layer to produce the output.

The complete implementation creates a `CenteredLayer` that subtracts the mean from its input, which is a simple example of a parameterless custom layer that performs data normalization.

## Estimated Time to Answer
2-3 minutes

## Related Concepts/Topics
- PyTorch nn.Module inheritance
- Forward propagation implementation
- Custom layer structure
- Mean subtraction and data centering
- Parameterless transformations