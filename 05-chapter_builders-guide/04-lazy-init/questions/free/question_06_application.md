# Question 6: Application - CNN Architecture Design

## Question Details
- **Question Number:** 6
- **Question Type:** Practical Problem
- **Difficulty Level:** Medium
- **Learning Objective:** Apply lazy initialization concepts to convolutional neural networks with varying input sizes
- **Estimated Time:** 8-10 minutes
- **Related Concepts:** CNNs, feature map dimensions, flexible input handling

## Question

You are designing a CNN for image classification. You want to reuse the same Python class definition across projects that use different input resolutions (224x224, 256x256, or 299x299) without editing the network code each time. Note: each resolution still requires its own separate model instance and training run; a single trained checkpoint cannot be shared across resolutions because the fully-connected layer weights depend on the flattened feature size. The CNN should have:

- 2 convolutional layers (32 and 64 filters, 3x3 kernels)
- MaxPooling after each conv layer
- 2 fully connected layers (512 and 10 units)
- ReLU activations throughout

**Part A (4 points):** Design the network using lazy initialization principles. Explain why lazy initialization is particularly beneficial for this scenario.

**Part B (3 points):** Demonstrate how your network handles different input sizes by showing the parameter shapes for two different input resolutions.

## Expected Answer

### Part A: Network Design with Lazy Initialization

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FlexibleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Convolutional layers - input channels will be inferred
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)  # Assumes RGB input
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        
        # Pooling layers
        self.pool = nn.MaxPool2d(2, 2)
        
        # Fully connected layers with lazy initialization
        # The first FC layer doesn't know its input size yet
        self.fc1 = nn.LazyLinear(512)
        self.fc2 = nn.Linear(512, 10)
        
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # Convolutional feature extraction
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        
        # Flatten for fully connected layers
        x = torch.flatten(x, 1)  # Keep batch dimension
        
        # Fully connected layers
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        
        return x

# Alternative using nn.Sequential for cleaner code
class FlexibleCNNSequential(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.AdaptiveAvgPool2d((7, 7))  # Alternative: ensure fixed size before FC
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.LazyLinear(512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
```

**Why Lazy Initialization is Beneficial Here:**

1. **Variable Input Dimensions:** Different image resolutions lead to different feature map sizes after convolution and pooling operations, so the flattened size fed to FC1 changes with resolution.
2. **Automatic Size Calculation:** With `nn.LazyLinear`, there is no need to manually compute the flattened feature size before defining FC1. The size is inferred on the first forward pass.
3. **Architecture Reusability:** The same class definition instantiates correctly for any resolution; only a new model instance (and fresh training) is needed per resolution.
4. **Maintenance Simplicity:** Changing conv layers, kernel sizes, or pooling strides does not require updating the FC layer input dimension by hand.

### Part B: Parameter Shapes for Different Input Sizes

```python
# Test with different input resolutions
model = FlexibleCNN()

# Test 1: 224x224 images
print("=== Testing with 224x224 images ===")
input_224 = torch.randn(1, 3, 224, 224)
output_224 = model(input_224)
print(f"Input shape: {input_224.shape}")
print(f"FC1 weight shape: {model.fc1.weight.shape}")
print(f"Output shape: {output_224.shape}")

# Reset model for different input size
model = FlexibleCNN()

# Test 2: 299x299 images  
print("\n=== Testing with 299x299 images ===")
input_299 = torch.randn(1, 3, 299, 299)
output_299 = model(input_299)
print(f"Input shape: {input_299.shape}")
print(f"FC1 weight shape: {model.fc1.weight.shape}")
print(f"Output shape: {output_299.shape}")
```

**Expected Output Analysis:**

**For 224x224 input:**
- After conv1 + pool: (1, 32, 112, 112)
- After conv2 + pool: (1, 64, 56, 56)
- After flatten: (1, 200704)  # 64 * 56 * 56
- FC1 weight shape: (512, 200704)

**For 299x299 input:**
- After conv1 + pool: (1, 32, 149, 149)  
- After conv2 + pool: (1, 64, 74, 74)
- After flatten: (1, 350464)  # 64 * 74 * 74
- FC1 weight shape: (512, 350464)

**Key Insight:** The same network architecture automatically adapts to different input sizes by adjusting the first FC layer's input dimension based on the flattened feature map size.

## Scoring Rubric
- **Part A (4 points):** 
  - Correct CNN architecture with lazy FC layer (2 points)
  - Clear explanation of lazy initialization benefits (2 points)
- **Part B (3 points):** 
  - Demonstration with different input sizes (2 points)
  - Correct parameter shape analysis (1 point)

## Extension Challenge
How would you modify this architecture to use `nn.AdaptiveAvgPool2d` to create a more robust solution that produces fixed-size features regardless of input resolution?
