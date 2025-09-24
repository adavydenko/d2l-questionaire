# Question 5: Application (Medium)

**Question Type:** Problem-solving Scenario  
**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of model parameter saving/loading workflow and troubleshooting  
**Estimated Time:** 5 minutes

## Question:
A data scientist has trained a neural network model and saved its parameters. However, when trying to load the model in a new script, they encounter an error. Examine the following code and identify what's wrong, then provide the corrected version.

**Training Script (working):**
```python
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(784, 128)
        self.layer2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = torch.relu(self.layer1(x))
        return self.layer2(x)

model = SimpleNet()
# ... training code ...
torch.save(model.state_dict(), 'trained_model.pth')
```

**Loading Script (problematic):**
```python
loaded_model = torch.load('trained_model.pth')
predictions = loaded_model(test_data)
```

## Expected Answer:

**Problem Identified:**
The loading script is trying to load the state dictionary directly as a model object. The `torch.load()` function returns the saved state dictionary (parameters), not a complete model object.

**Corrected Loading Script:**
```python
# First: Define the model architecture
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(784, 128)
        self.layer2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = torch.relu(self.layer1(x))
        return self.layer2(x)

# Second: Create model instance and load parameters
loaded_model = SimpleNet()
loaded_model.load_state_dict(torch.load('trained_model.pth'))
loaded_model.eval()  # Set to evaluation mode

# Third: Use the model
predictions = loaded_model(test_data)
```

## Detailed Explanation:

**Key Steps for Proper Model Loading:**
1. **Recreate Architecture**: Define the exact same model class
2. **Instantiate Model**: Create a new instance of the model
3. **Load Parameters**: Use `load_state_dict()` to load saved parameters
4. **Set Evaluation Mode**: Call `eval()` for inference

**Common Mistakes:**
- Trying to use `torch.load()` result directly as a model
- Forgetting to recreate the model architecture
- Not setting the model to evaluation mode for inference

## Related Concepts/Topics:
- Model state dictionary
- Model architecture reconstruction
- Evaluation vs training mode
- Error handling in model loading

## Reference to Material:
Based on chapter guidance: "To reinstate a model, its architecture must be generated in code, then parameters loaded from disk."