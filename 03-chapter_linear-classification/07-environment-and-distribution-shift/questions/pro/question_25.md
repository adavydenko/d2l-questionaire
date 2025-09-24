# Question 25 - Easy

## Question Type
Code Completion

## Difficulty Level
Easy

## Learning Objective
Complete basic distribution shift detection code

## Question
Complete the following PyTorch function to detect distribution shift by training a binary classifier to distinguish between source and target data:

```python
import torch
import torch.nn as nn

def detect_distribution_shift(source_data, target_data, threshold=0.6):
    # Create binary classification dataset
    X = torch.cat([source_data, target_data])
    y = ________  # Create labels: 0 for source, 1 for target
    
    # Simple binary classifier
    classifier = nn.Sequential(
        nn.Linear(source_data.shape[1], 64),
        nn.ReLU(),
        nn.Linear(64, 1),
        ________  # Add final activation
    )
    
    # Training code here...
    
    # Test classifier accuracy
    with torch.no_grad():
        predictions = classifier(X)
        accuracy = ________  # Calculate binary accuracy
    
    return accuracy > threshold  # True if shift detected
```

## Answer Options
N/A

## Correct Answer
Missing code: (1) y = torch.cat([torch.zeros(len(source_data)), torch.ones(len(target_data))]) (2) nn.Sigmoid() (3) accuracy = ((predictions > 0.5).float() == y.unsqueeze(1)).float().mean()

## Detailed Explanation
The function implements distribution shift detection by training a binary classifier to distinguish between source and target data. If the classifier achieves high accuracy (> threshold), it indicates the distributions are sufficiently different to be distinguishable, suggesting distribution shift. The labels assign 0 to source data and 1 to target data. Sigmoid activation converts logits to probabilities for binary classification. Accuracy calculation compares thresholded predictions (> 0.5) with true labels. High accuracy indicates successful domain discrimination, implying distribution shift is present.

## Estimated Time
8 minutes

## Related Concepts
Binary Classification, Domain Discrimination, Basic PyTorch

---
*Generated for Deep Learning Course - Environment and Distribution Shift*  
*Author: MiniMax Agent*  
*Date: 2025-09-19*
