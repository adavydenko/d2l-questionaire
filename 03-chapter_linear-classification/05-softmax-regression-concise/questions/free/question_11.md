# Question 11

**Type:** Design Problem  
**Difficulty Level:** Medium  
**Learning Objective:** Apply softmax regression concepts to design solutions for new problem domains

## Question Text

You are tasked with building a softmax regression model for a medical diagnosis system that classifies X-ray images into 5 categories: Normal, Pneumonia, Fracture, Tumor, and Other. The dataset contains 50,000 images of size 512×512 grayscale.

**Part A:** Design the complete model architecture using PyTorch, including all necessary components.  
**Part B:** Identify three specific challenges this application might face compared to Fashion-MNIST classification.  
**Part C:** Propose solutions for each challenge, explaining your reasoning.

## Correct Answer

**Part A: Model Architecture Design**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MedicalSoftmaxRegression(nn.Module):
    def __init__(self, num_classes=5, dropout_rate=0.3):
        super().__init__()
        # Input: 512x512x1 = 262,144 features after flattening
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(dropout_rate)
        self.linear = nn.Linear(512 * 512, num_classes)
        
    def forward(self, x):
        x = self.flatten(x)  # [batch_size, 262144]
        x = self.dropout(x)  # Regularization
        x = self.linear(x)   # [batch_size, 5]
        return x  # Return logits for cross-entropy loss

# Loss function
def compute_loss(logits, targets):
    return F.cross_entropy(logits, targets)

# Model instantiation
model = MedicalSoftmaxRegression(num_classes=5)
```

**Part B: Specific Challenges**

1. **Class Imbalance:**
   - Medical datasets often have unequal class distributions
   - "Normal" cases might be overrepresented vs. rare conditions
   - Standard accuracy metrics can be misleading

2. **High-Stakes Decision Making:**
   - Misclassification has serious medical consequences
   - Need high precision and recall, especially for critical conditions
   - Requires confidence estimation and uncertainty quantification

3. **Large Input Dimensionality:**
   - 512×512 = 262,144 features per image
   - Leads to >1.3 billion parameters (262,144 × 5 + 5)
   - Increased risk of overfitting and computational requirements

**Part C: Proposed Solutions**

1. **Addressing Class Imbalance:**
   ```python
   # Weighted loss function
   class_weights = torch.tensor([0.5, 2.0, 3.0, 4.0, 2.5])  # Adjust based on data
   criterion = nn.CrossEntropyLoss(weight=class_weights)
   
   # Alternative: Focal Loss for hard examples
   # Use balanced accuracy and F1-score metrics
   ```

2. **High-Stakes Decision Support:**
   ```python
   # Add confidence estimation
   def predict_with_confidence(model, x):
       logits = model(x)
       probabilities = F.softmax(logits, dim=1)
       confidence = torch.max(probabilities, dim=1)[0]
       predictions = torch.argmax(probabilities, dim=1)
       return predictions, confidence
   
   # Implement uncertainty thresholds
   # Flag low-confidence predictions for human review
   ```

3. **Managing High Dimensionality:**
   ```python
   # Option 1: Image preprocessing
   transform = transforms.Compose([
       transforms.Resize((128, 128)),  # Reduce to 128x128
       transforms.Normalize(mean=[0.5], std=[0.5])
   ])
   
   # Option 2: Add regularization
   class RegularizedModel(nn.Module):
       def __init__(self):
           super().__init__()
           self.flatten = nn.Flatten()
           self.dropout1 = nn.Dropout(0.5)
           self.linear = nn.Linear(128 * 128, 5)
           
   # Option 3: Use feature extraction (PCA/autoencoder)
   ```

## Detailed Explanation

**Key Design Considerations:**
- **Dropout for regularization:** Essential given high parameter count
- **Appropriate loss weighting:** Critical for medical applications
- **Confidence estimation:** Important for clinical decision support
- **Dimensionality management:** Balance between information retention and computational feasibility

**Real-world Relevance:**
This problem reflects actual challenges in medical AI, where softmax regression serves as a baseline before moving to more complex architectures.

## Estimated Time to Answer
10 minutes

## Related Concepts/Topics
- Medical AI applications
- Class imbalance handling
- High-dimensional data processing
- Uncertainty quantification
- Ethical AI in healthcare
- Regularization techniques