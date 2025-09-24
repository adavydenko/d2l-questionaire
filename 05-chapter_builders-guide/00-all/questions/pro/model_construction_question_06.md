# Model Construction - Question 6

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** Problem Solving  
**Difficulty Level:** Medium (Application)  
**Learning Objective:** Apply arbitrary code execution in forward propagation for dynamic behavior  
**Estimated Time:** 12 minutes  
**Related Concepts:** Dynamic computation graphs, conditional execution, forward method flexibility

**Question Text:**  
Design a PyTorch module called `AdaptiveDropout` that applies different dropout rates based on the training phase and input statistics. During training, if the input's standard deviation is below a threshold, use a higher dropout rate; otherwise, use a lower rate. During evaluation, apply no dropout.

**Correct Answer:**
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveDropout(nn.Module):
    def __init__(self, low_dropout=0.1, high_dropout=0.5, std_threshold=1.0):
        super().__init__()
        self.low_dropout = low_dropout
        self.high_dropout = high_dropout
        self.std_threshold = std_threshold
    
    def forward(self, x):
        if not self.training:
            return x
        
        # Calculate input statistics
        input_std = torch.std(x)
        
        # Determine dropout rate based on input statistics
        if input_std < self.std_threshold:
            dropout_rate = self.high_dropout
        else:
            dropout_rate = self.low_dropout
        
        # Apply dropout with determined rate
        return F.dropout(x, p=dropout_rate, training=self.training)
```

**Detailed Explanation:**  
This module demonstrates executing arbitrary code in the forward method to implement dynamic behavior. Key aspects include: checking the training mode using `self.training` (automatically managed by PyTorch), computing input statistics during forward pass, making conditional decisions based on computed values, and applying different operations accordingly. This pattern is powerful for implementing adaptive algorithms, attention mechanisms, or any module that needs to change behavior based on input characteristics or training state. The arbitrary code execution capability in PyTorch's forward method enables sophisticated dynamic neural networks that can adapt their computation based on data or context.

---