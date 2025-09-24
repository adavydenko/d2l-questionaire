# Question 24: Implementing Covariate Shift Correction

**Type:** Coding Implementation  
**Difficulty:** Medium (Coding)  
**Learning Objective:** Implement practical distribution shift correction methods  
**Estimated Time:** 15 minutes

## Question

Implement a covariate shift correction system using PyTorch. Your implementation should include:

1. **Binary domain classifier** to distinguish source and target distributions
2. **Importance weight calculation** using logistic regression outputs
3. **Weighted loss function** for the main task
4. **Complete training loop** with both domain adaptation and task training

**Given Setup:**
```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Sample data (replace with actual data loading)
source_X = torch.randn(1000, 10)  # Source features
source_y = torch.randint(0, 2, (1000,))  # Source labels
target_X = torch.randn(500, 10)   # Target features (unlabeled)
```

**Tasks:**
1. Implement the domain classifier
2. Implement importance weight calculation
3. Create weighted loss function
4. Write the complete training procedure
5. Add a method to evaluate shift detection accuracy

## Answer

**Correct Answer:**

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

class DomainClassifier(nn.Module):
    """Binary classifier to distinguish source vs target domains"""
    def __init__(self, input_dim):
        super(DomainClassifier, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.classifier(x).squeeze()

class TaskClassifier(nn.Module):
    """Main task classifier (e.g., binary classification)"""
    def __init__(self, input_dim, num_classes=2):
        super(TaskClassifier, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x):
        return self.classifier(x)

class CovariateShiftCorrector:
    """Complete covariate shift correction system"""
    
    def __init__(self, input_dim, num_classes=2, device='cpu'):
        self.device = device
        self.domain_classifier = DomainClassifier(input_dim).to(device)
        self.task_classifier = TaskClassifier(input_dim, num_classes).to(device)
        
        # Optimizers
        self.domain_optimizer = optim.Adam(self.domain_classifier.parameters(), lr=0.001)
        self.task_optimizer = optim.Adam(self.task_classifier.parameters(), lr=0.001)
        
    def train_domain_classifier(self, source_X, target_X, epochs=50):
        """Train binary classifier to distinguish domains"""
        
        # Create domain labels (0 for source, 1 for target)
        source_domain_labels = torch.zeros(len(source_X))
        target_domain_labels = torch.ones(len(target_X))
        
        # Combine data
        domain_X = torch.cat([source_X, target_X], dim=0)
        domain_y = torch.cat([source_domain_labels, target_domain_labels], dim=0)
        
        # Create dataset and dataloader
        domain_dataset = TensorDataset(domain_X, domain_y)
        domain_loader = DataLoader(domain_dataset, batch_size=64, shuffle=True)
        
        self.domain_classifier.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_X, batch_y in domain_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                self.domain_optimizer.zero_grad()
                
                # Forward pass
                domain_pred = self.domain_classifier(batch_X)
                loss = F.binary_cross_entropy(domain_pred, batch_y)
                
                # Backward pass
                loss.backward()
                self.domain_optimizer.step()
                
                total_loss += loss.item()
            
            if epoch % 10 == 0:
                print(f"Domain Classifier Epoch {epoch}, Loss: {total_loss/len(domain_loader):.4f}")
    
    def calculate_importance_weights(self, source_X, clip_value=5.0):
        """Calculate importance weights for source examples"""
        self.domain_classifier.eval()
        
        with torch.no_grad():
            source_X = source_X.to(self.device)
            
            # Get domain probabilities
            # P(domain=1|x) = probability of being target domain
            prob_target = self.domain_classifier(source_X)
            prob_source = 1 - prob_target
            
            # Calculate importance weights: P(target)/P(source)
            # Add small epsilon to avoid division by zero
            epsilon = 1e-8
            importance_weights = prob_target / (prob_source + epsilon)
            
            # Clip weights to avoid extreme values
            importance_weights = torch.clamp(importance_weights, max=clip_value)
            
            return importance_weights
    
    def weighted_loss(self, predictions, targets, weights):
        """Calculate weighted cross-entropy loss"""
        # Standard cross-entropy loss
        losses = F.cross_entropy(predictions, targets, reduction='none')
        
        # Apply importance weights
        weighted_losses = losses * weights
        
        # Return mean weighted loss
        return weighted_losses.mean()
    
    def train_task_classifier(self, source_X, source_y, epochs=100):
        """Train main task classifier with importance weighting"""
        
        # Calculate importance weights
        importance_weights = self.calculate_importance_weights(source_X)
        
        # Create dataset
        task_dataset = TensorDataset(source_X, source_y, importance_weights)
        task_loader = DataLoader(task_dataset, batch_size=64, shuffle=True)
        
        self.task_classifier.train()
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0
            
            for batch_X, batch_y, batch_weights in task_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device) 
                batch_weights = batch_weights.to(self.device)
                
                self.task_optimizer.zero_grad()
                
                # Forward pass
                task_pred = self.task_classifier(batch_X)
                loss = self.weighted_loss(task_pred, batch_y, batch_weights)
                
                # Backward pass
                loss.backward()
                self.task_optimizer.step()
                
                total_loss += loss.item()
                
                # Calculate accuracy
                _, predicted = torch.max(task_pred.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()
            
            if epoch % 20 == 0:
                accuracy = 100 * correct / total
                print(f"Task Classifier Epoch {epoch}, Loss: {total_loss/len(task_loader):.4f}, Accuracy: {accuracy:.2f}%")
    
    def evaluate_domain_classifier(self, source_X, target_X):
        """Evaluate how well the domain classifier can distinguish domains"""
        self.domain_classifier.eval()
        
        with torch.no_grad():
            # Test on source data (should predict 0)
            source_pred = self.domain_classifier(source_X.to(self.device))
            source_accuracy = (source_pred < 0.5).float().mean().item()
            
            # Test on target data (should predict 1)
            target_pred = self.domain_classifier(target_X.to(self.device))
            target_accuracy = (target_pred >= 0.5).float().mean().item()
            
            overall_accuracy = (source_accuracy + target_accuracy) / 2
            
            print(f"Domain Classifier Performance:")
            print(f"  Source Accuracy: {source_accuracy:.3f}")
            print(f"  Target Accuracy: {target_accuracy:.3f}")
            print(f"  Overall Accuracy: {overall_accuracy:.3f}")
            
            return overall_accuracy
    
    def predict(self, X):
        """Make predictions on new data"""
        self.task_classifier.eval()
        with torch.no_grad():
            X = X.to(self.device)
            logits = self.task_classifier(X)
            probabilities = F.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)
            return predictions, probabilities

# Example usage and testing
def main():
    # Generate synthetic data with covariate shift
    torch.manual_seed(42)
    
    # Source domain: mean=0
    source_X = torch.randn(1000, 10)
    source_y = (source_X.sum(dim=1) > 0).long()  # Simple rule for labels
    
    # Target domain: mean=1 (covariate shift)
    target_X = torch.randn(500, 10) + 1.0  # Shifted distribution
    
    # Initialize corrector
    corrector = CovariateShiftCorrector(input_dim=10, num_classes=2)
    
    print("Training domain classifier...")
    corrector.train_domain_classifier(source_X, target_X, epochs=50)
    
    print("\nEvaluating domain classifier...")
    domain_accuracy = corrector.evaluate_domain_classifier(source_X, target_X)
    
    print("\nTraining task classifier with importance weighting...")
    corrector.train_task_classifier(source_X, source_y, epochs=100)
    
    print("\nAnalyzing importance weights...")
    weights = corrector.calculate_importance_weights(source_X)
    print(f"Importance weights - Mean: {weights.mean().item():.3f}, Std: {weights.std().item():.3f}")
    print(f"Weight range: [{weights.min().item():.3f}, {weights.max().item():.3f}]")
    
    # Test predictions on target domain
    print("\nTesting on target domain...")
    target_y_true = (target_X.sum(dim=1) > 0).long()  # True labels for evaluation
    predictions, probabilities = corrector.predict(target_X)
    accuracy = (predictions == target_y_true).float().mean().item()
    print(f"Target domain accuracy: {accuracy:.3f}")

if __name__ == "__main__":
    main()
```

## Explanation

**Key Components:**

1. **Domain Classifier:** Learns to distinguish between source and target distributions
2. **Importance Weights:** Calculated as P(target)/P(source) using domain classifier outputs
3. **Weighted Loss:** Applies importance weights to training examples
4. **Complete Pipeline:** Integrates domain adaptation with task learning

**Important Implementation Details:**
- **Weight clipping** prevents extreme importance weights
- **Epsilon addition** prevents division by zero
- **Separate optimizers** for domain and task classifiers
- **Evaluation metrics** for both domain classification and final task

## Related Concepts
- PyTorch Implementation
- Importance Sampling
- Domain Adaptation
- Weighted Learning