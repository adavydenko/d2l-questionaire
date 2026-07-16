# Model Construction - Question 7

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** Debug and Fix  
**Difficulty Level:** Medium (Application)  
**Learning Objective:** Identify and resolve incorrect layer ordering in Sequential module usage  
**Estimated Time:** 10 minutes  
**Related Concepts:** nn.Sequential, layer ordering, BatchNorm, forward pass debugging

**Question Text:**  
A student created the following model but it's producing unexpected results. Identify the issues and provide a corrected version:

```python
import torch.nn as nn

class BrokenModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        return self.features(x)
```

**Correct Answer:**  
Issues identified:
1. **Incorrect ordering**: ReLU should come after BatchNorm2d
2. **Missing pooling**: No pooling after second conv layer

**Corrected version:**
```python
import torch.nn as nn

class CorrectedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        return self.features(x)
```

**Detailed Explanation:**  
The two bugs were: (1) incorrect layer ordering — in the first conv block, ReLU appeared after MaxPool2d instead of after BatchNorm2d, and in the second conv block, ReLU appeared before BatchNorm2d; the standard pattern is Conv → BN → ReLU so that normalization acts on pre-activation values; (2) missing spatial downsampling after the second convolutional layer — the original code relies solely on AdaptiveAvgPool2d, omitting an intermediate MaxPool2d that would normally reduce spatial dimensions after the second conv block. Sequential modules work well here because the data flow is fully linear.

---
