# Model Construction - Question 5

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** Code Implementation  
**Difficulty Level:** Medium (Application)  
**Learning Objective:** Implement nested modules and understand module composition  
**Estimated Time:** 10 minutes  
**Related Concepts:** Module nesting, nn.ModuleList, complex architectures

**Question Text:**  
Implement a PyTorch module called `ResidualBlock` that contains two convolutional layers with batch normalization and ReLU activation, plus a residual connection. The block should handle the case where input and output dimensions might differ.

**Correct Answer:**
```python
import torch.nn as nn
import torch

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        
        # Main path
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Skip connection
        self.skip_connection = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip_connection = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        identity = self.skip_connection(identity)
        out += identity
        out = self.relu(out)
        
        return out
```

**Detailed Explanation:**  
This implementation demonstrates several key concepts: module nesting (each component is a sub-module), conditional architecture (skip connection adapts based on dimensions), and proper parameter management. The main path consists of two conv-batchnorm-relu blocks. The skip connection uses an empty Sequential when no transformation is needed, or a 1x1 convolution when dimensions change. This design pattern is fundamental in modern architectures like ResNet. The use of nn.Sequential for the skip connection shows how to compose modules conditionally, and the overall structure demonstrates how complex blocks can be built from simpler components.

---