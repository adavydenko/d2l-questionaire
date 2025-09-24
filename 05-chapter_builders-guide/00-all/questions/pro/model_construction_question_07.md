# Model Construction - Question 7

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** Debug and Fix  
**Difficulty Level:** Medium (Application)  
**Learning Objective:** Identify and resolve common issues in Sequential module usage  
**Estimated Time:** 10 minutes  
**Related Concepts:** nn.Sequential limitations, module ordering, forward pass debugging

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
3. **Suboptimal structure**: Mixed feature extraction and classification in one Sequential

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
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
```

**Detailed Explanation:**  
The main issues were: incorrect layer ordering (ReLU should follow BatchNorm2d for proper normalization), missing pooling after the second convolutional layer (could cause dimension issues), and mixing feature extraction with classification in a single Sequential block. The corrected version follows the standard conv-bn-relu-pool pattern, separates feature extraction from classification for better modularity, and ensures proper information flow. This separation also makes the model more interpretable and easier to modify. Sequential modules work best when the data flow is truly linear and doesn't require complex branching or skip connections.

---