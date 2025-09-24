# Question 13: Practical Hyperparameter Tuning

**Type:** Practical Problem-Solving  
**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of hyperparameter effects and tuning strategies in softmax regression

## Question:
You are training a softmax regression model for classifying emails into 10 categories (spam, promotions, social, updates, etc.). After initial training, you observe the following issues:

**Issue 1:** Training accuracy reaches 95% but validation accuracy plateaus at 75%  
**Issue 2:** The model seems to always predict the three most common classes (which represent 60% of the data)  
**Issue 3:** Training loss decreases very slowly and seems to get stuck  

For each issue, identify the most likely cause and propose specific solutions with hyperparameter adjustments.

## Correct Answer:

## Issue Analysis and Solutions:

### **Issue 1: Training Accuracy 95%, Validation Accuracy 75%**

**Diagnosis:** **Overfitting** - Large gap between training and validation performance indicates the model is memorizing training data rather than learning generalizable patterns.

**Root Causes:**
- Model complexity too high for available data
- Insufficient regularization
- Training for too many epochs without early stopping

**Solutions:**
1. **Add Regularization:**
   ```python
   # L2 regularization (weight decay)
   optimizer = optim.SGD(model.parameters(), lr=0.01, weight_decay=1e-4)
   
   # Or add L1/L2 regularization to loss
   l2_reg = torch.norm(model.linear.weight)
   total_loss = cross_entropy_loss + 0.01 * l2_reg
   ```

2. **Early Stopping:**
   ```python
   # Stop training when validation loss stops improving
   patience = 10
   if val_loss doesn't improve for 10 epochs: stop training
   ```

3. **Dropout (if using hidden layers):**
   ```python
   self.dropout = nn.Dropout(0.2)
   ```

4. **Reduce Model Complexity:**
   - Use fewer features (feature selection)
   - Reduce learning rate to 0.001

### **Issue 2: Model Only Predicts Common Classes**

**Diagnosis:** **Class Imbalance Problem** - Model bias toward majority classes due to imbalanced training data (60% of data in 3 classes).

**Root Causes:**
- Standard cross-entropy loss treats all classes equally
- Optimizer finds local minimum favoring majority classes
- Insufficient representation of minority classes

**Solutions:**
1. **Weighted Loss Function:**
   ```python
   # Calculate class weights inversely proportional to frequency
   class_counts = torch.bincount(y_train)
   class_weights = 1.0 / class_counts.float()
   class_weights = class_weights / class_weights.sum() * len(class_weights)
   
   criterion = nn.CrossEntropyLoss(weight=class_weights)
   ```

2. **Balanced Sampling:**
   ```python
   from torch.utils.data import WeightedRandomSampler
   
   sample_weights = class_weights[y_train]
   sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
   dataloader = DataLoader(dataset, sampler=sampler)
   ```

3. **Focal Loss (Advanced):**
   ```python
   # Focal loss focuses learning on hard examples
   class FocalLoss(nn.Module):
       def __init__(self, alpha=1, gamma=2):
           super().__init__()
           self.alpha = alpha
           self.gamma = gamma
           
       def forward(self, inputs, targets):
           ce_loss = F.cross_entropy(inputs, targets, reduction='none')
           pt = torch.exp(-ce_loss)
           focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
           return focal_loss.mean()
   ```

4. **Threshold Adjustment:**
   ```python
   # Use different decision thresholds per class
   adjusted_predictions = apply_class_specific_thresholds(probabilities)
   ```

### **Issue 3: Slow Training Loss Decrease**

**Diagnosis:** **Poor Optimization Dynamics** - Training is stuck in flat regions or using suboptimal hyperparameters.

**Root Causes:**
- Learning rate too small or too large
- Poor weight initialization
- Gradient vanishing in flat loss regions
- Suboptimal optimizer choice

**Solutions:**
1. **Learning Rate Scheduling:**
   ```python
   # Adaptive learning rate
   scheduler = optim.lr_scheduler.ReduceLROnPlateau(
       optimizer, mode='min', factor=0.5, patience=5
   )
   
   # Or step decay
   scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
   ```

2. **Better Optimizer:**
   ```python
   # Adam often works better than SGD
   optimizer = optim.Adam(model.parameters(), lr=0.001)
   
   # Or AdamW with weight decay
   optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
   ```

3. **Learning Rate Finding:**
   ```python
   # Systematic learning rate search
   lr_range = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
   for lr in lr_range:
       test_model_with_lr(lr)
   ```

4. **Gradient Clipping:**
   ```python
   # Prevent gradient explosion
   torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
   ```

5. **Better Weight Initialization:**
   ```python
   # Xavier/Glorot initialization for linear layers
   def init_weights(m):
       if isinstance(m, nn.Linear):
           torch.nn.init.xavier_uniform_(m.weight)
           m.bias.data.fill_(0.01)
   
   model.apply(init_weights)
   ```

## Comprehensive Solution Strategy:

```python
# Combined approach addressing all issues
class ImprovedSoftmaxRegression(nn.Module):
    def __init__(self, input_dim, num_classes, dropout_rate=0.2):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        self.dropout = nn.Dropout(dropout_rate)
        self.init_weights()
    
    def init_weights(self):
        torch.nn.init.xavier_uniform_(self.linear.weight)
        self.linear.bias.data.fill_(0.01)
    
    def forward(self, x):
        x = self.dropout(x)  # Apply dropout to inputs
        return self.linear(x)

# Training setup addressing all issues
model = ImprovedSoftmaxRegression(input_dim, 10, dropout_rate=0.3)

# Weighted loss for class imbalance
class_weights = compute_class_weights(y_train)
criterion = nn.CrossEntropyLoss(weight=class_weights)

# Better optimizer
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

# Learning rate scheduling
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)

# Early stopping
early_stopping = EarlyStopping(patience=15, min_delta=1e-4)
```

## Key Insights:
- **Multiple issues often interconnect** - class imbalance can cause overfitting and slow convergence
- **Systematic debugging approach** - address one issue at a time and measure impact
- **Validation metrics are crucial** - always monitor generalization performance
- **Domain knowledge helps** - understanding email classification helps guide solutions

## Related Concepts:
- Overfitting and regularization
- Class imbalance handling
- Optimization algorithms
- Learning rate scheduling
- Model validation strategies

**Estimated Time:** 12 minutes

**Reference:** Practical training strategies and common issues in softmax regression