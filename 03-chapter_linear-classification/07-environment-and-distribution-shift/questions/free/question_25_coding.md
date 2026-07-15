# Question 25: Label Shift Correction with Confusion Matrix

**Type:** Coding Implementation  
**Difficulty:** Medium (Coding)  
**Learning Objective:** Implement label shift correction using confusion matrix method  
**Estimated Time:** 12 minutes

## Question

Implement a label shift correction system that:

1. **Trains a classifier** on source domain data
2. **Computes confusion matrix** on validation data
3. **Estimates target label distribution** using model predictions
4. **Calculates importance weights** for label shift correction
5. **Retrains with weighted loss** function

**Given Data:**
```python
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import confusion_matrix

# Source domain: balanced classes
source_X = torch.randn(1200, 8)
source_y = torch.randint(0, 3, (1200,))  # 3 classes

# Target domain: imbalanced classes (but same P(X|Y))
target_X = torch.randn(600, 8)  # Unlabeled target data
```

**Implement:**
1. Simple neural network classifier
2. Confusion matrix computation
3. Target distribution estimation
4. Label importance weight calculation
5. Complete correction pipeline

## Answer

**Correct Answer:**

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import confusion_matrix
from collections import Counter

class SimpleClassifier(nn.Module):
    """Simple neural network for classification"""
    def __init__(self, input_dim, num_classes):
        super(SimpleClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x):
        return self.network(x)

class LabelShiftCorrector:
    """Label shift correction using confusion matrix method"""
    
    def __init__(self, input_dim, num_classes, device='cpu'):
        self.num_classes = num_classes
        self.device = device
        self.classifier = SimpleClassifier(input_dim, num_classes).to(device)
        self.optimizer = optim.Adam(self.classifier.parameters(), lr=0.001)
        
        # Store important matrices and distributions
        self.confusion_matrix = None
        self.source_label_dist = None
        self.target_label_dist = None
        self.importance_weights = None
    
    def train_initial_classifier(self, train_X, train_y, val_X, val_y, epochs=100):
        """Train classifier on source domain and compute confusion matrix"""
        
        # Create datasets
        train_dataset = TensorDataset(train_X, train_y)
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        
        self.classifier.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                
                outputs = self.classifier(batch_X)
                loss = F.cross_entropy(outputs, batch_y)
                
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
            
            if epoch % 20 == 0:
                val_acc = self.evaluate(val_X, val_y)
                print(f"Epoch {epoch}, Loss: {total_loss/len(train_loader):.4f}, Val Acc: {val_acc:.3f}")
        
        # Compute confusion matrix on validation data
        self.compute_confusion_matrix(val_X, val_y)
        
        # Store source label distribution
        self.source_label_dist = self.compute_label_distribution(train_y)
        print(f"Source label distribution: {self.source_label_dist}")
    
    def compute_confusion_matrix(self, val_X, val_y):
        """Compute confusion matrix on validation data"""
        self.classifier.eval()
        
        with torch.no_grad():
            val_X = val_X.to(self.device)
            outputs = self.classifier(val_X)
            predictions = torch.argmax(outputs, dim=1).cpu().numpy()
            true_labels = val_y.numpy()
        
        # Compute confusion matrix (rows=true labels, columns=predictions)
        cm = confusion_matrix(true_labels, predictions, labels=range(self.num_classes))
        
        # Normalize to get probabilities
        self.confusion_matrix = cm.astype(float)
        for j in range(self.num_classes):
            if cm[:, j].sum() > 0:
                self.confusion_matrix[:, j] = cm[:, j] / cm[:, j].sum()
        
        print("Confusion Matrix (P(predicted=i|true=j)):")
        print(self.confusion_matrix)
        return self.confusion_matrix
    
    def estimate_target_distribution(self, target_X):
        """Estimate target label distribution using confusion matrix method"""
        self.classifier.eval()
        
        # Get predictions on target data
        with torch.no_grad():
            target_X = target_X.to(self.device)
            outputs = self.classifier(target_X)
            predictions = torch.argmax(outputs, dim=1).cpu().numpy()
        
        # Compute mean prediction distribution
        pred_counts = Counter(predictions)
        mu_hat = np.zeros(self.num_classes)
        total_predictions = len(predictions)
        
        for i in range(self.num_classes):
            mu_hat[i] = pred_counts.get(i, 0) / total_predictions
        
        print(f"Target prediction distribution (μ̂): {mu_hat}")
        
        # Solve linear system: C * p(y) = μ̂
        # where C is confusion matrix and p(y) is target label distribution
        try:
            # Check if confusion matrix is invertible
            det = np.linalg.det(self.confusion_matrix)
            if abs(det) < 1e-6:
                print("Warning: Confusion matrix is nearly singular!")
                # Add small regularization
                regularized_cm = self.confusion_matrix + 1e-6 * np.eye(self.num_classes)
                self.target_label_dist = np.linalg.solve(regularized_cm, mu_hat)
            else:
                self.target_label_dist = np.linalg.solve(self.confusion_matrix, mu_hat)
            
            # Ensure probabilities are non-negative and sum to 1
            self.target_label_dist = np.maximum(self.target_label_dist, 0)
            self.target_label_dist = self.target_label_dist / self.target_label_dist.sum()
            
            print(f"Estimated target label distribution: {self.target_label_dist}")
            
        except np.linalg.LinAlgError:
            print("Error: Could not solve linear system. Using uniform distribution.")
            self.target_label_dist = np.ones(self.num_classes) / self.num_classes
        
        return self.target_label_dist
    
    def calculate_importance_weights(self):
        """Calculate importance weights for each class"""
        if self.source_label_dist is None or self.target_label_dist is None:
            raise ValueError("Need to estimate distributions first!")
        
        # Importance weights: p_target(y) / p_source(y)
        self.importance_weights = np.zeros(self.num_classes)
        
        for i in range(self.num_classes):
            if self.source_label_dist[i] > 0:
                self.importance_weights[i] = self.target_label_dist[i] / self.source_label_dist[i]
            else:
                self.importance_weights[i] = 1.0  # Fallback for unseen classes
        
        print(f"Importance weights: {self.importance_weights}")
        return self.importance_weights
    
    def train_with_importance_weights(self, train_X, train_y, epochs=50):
        """Retrain classifier using importance weights"""
        if self.importance_weights is None:
            raise ValueError("Need to calculate importance weights first!")
        
        # Convert labels to importance weights
        sample_weights = torch.tensor([self.importance_weights[y.item()] for y in train_y], 
                                    dtype=torch.float32)
        
        # Create dataset with weights
        train_dataset = TensorDataset(train_X, train_y, sample_weights)
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        
        # Reset optimizer for retraining
        self.optimizer = optim.Adam(self.classifier.parameters(), lr=0.001)
        
        self.classifier.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_X, batch_y, batch_weights in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                batch_weights = batch_weights.to(self.device)
                
                self.optimizer.zero_grad()
                
                outputs = self.classifier(batch_X)
                
                # Compute weighted loss
                losses = F.cross_entropy(outputs, batch_y, reduction='none')
                weighted_loss = (losses * batch_weights).mean()
                
                weighted_loss.backward()
                self.optimizer.step()
                
                total_loss += weighted_loss.item()
            
            if epoch % 10 == 0:
                print(f"Weighted Training Epoch {epoch}, Loss: {total_loss/len(train_loader):.4f}")
    
    def compute_label_distribution(self, labels):
        """Compute empirical label distribution"""
        if isinstance(labels, torch.Tensor):
            labels = labels.numpy()
        
        counts = Counter(labels)
        total = len(labels)
        distribution = np.zeros(self.num_classes)
        
        for i in range(self.num_classes):
            distribution[i] = counts.get(i, 0) / total
        
        return distribution
    
    def evaluate(self, X, y):
        """Evaluate classifier accuracy"""
        self.classifier.eval()
        with torch.no_grad():
            X = X.to(self.device)
            outputs = self.classifier(X)
            predictions = torch.argmax(outputs, dim=1)
            accuracy = (predictions.cpu() == y).float().mean().item()
        return accuracy
    
    def predict(self, X):
        """Make predictions"""
        self.classifier.eval()
        with torch.no_grad():
            X = X.to(self.device)
            outputs = self.classifier(X)
            probabilities = F.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
        return predictions.cpu(), probabilities.cpu()

# Example usage and testing
def main():
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Generate source data (balanced)
    source_X = torch.randn(1200, 8)
    source_y = torch.randint(0, 3, (1200,))  # Balanced classes
    
    # Split source data
    train_X, val_X = source_X[:800], source_X[800:]
    train_y, val_y = source_y[:800], source_y[800:]
    
    # Generate target data with label shift
    target_X = torch.randn(600, 8)
    # Simulate label shift: create imbalanced target labels for evaluation
    target_y = torch.cat([
        torch.zeros(300, dtype=torch.long),  # 50% class 0
        torch.ones(200, dtype=torch.long),   # 33% class 1  
        torch.full((100,), 2, dtype=torch.long)  # 17% class 2
    ])
    
    print("Target true distribution:", Counter(target_y.numpy()))
    
    # Initialize corrector
    corrector = LabelShiftCorrector(input_dim=8, num_classes=3)
    
    print("=== Phase 1: Initial Training ===")
    corrector.train_initial_classifier(train_X, train_y, val_X, val_y, epochs=100)
    
    print("\n=== Phase 2: Target Distribution Estimation ===")
    corrector.estimate_target_distribution(target_X)
    
    print("\n=== Phase 3: Importance Weight Calculation ===")
    corrector.calculate_importance_weights()
    
    print("\n=== Phase 4: Weighted Retraining ===")
    corrector.train_with_importance_weights(train_X, train_y, epochs=50)
    
    print("\n=== Evaluation ===")
    # Test on target domain
    target_accuracy = corrector.evaluate(target_X, target_y)
    print(f"Target domain accuracy after correction: {target_accuracy:.3f}")
    
    # Compare with uncorrected baseline (train without weights)
    print("\n=== Baseline Comparison ===")
    baseline = LabelShiftCorrector(input_dim=8, num_classes=3)
    baseline.train_initial_classifier(train_X, train_y, val_X, val_y, epochs=100)
    baseline_accuracy = baseline.evaluate(target_X, target_y)
    print(f"Baseline accuracy (no correction): {baseline_accuracy:.3f}")
    print(f"Improvement: {target_accuracy - baseline_accuracy:.3f}")

if __name__ == "__main__":
    main()
```

## Key Implementation Details

**1. Confusion Matrix Method:**
- Confusion matrix C where C[i,j] = P(predicted=i|true=j)
- Linear system: C * p(y) = μ̂ where μ̂ is observed prediction distribution
- Solve for target label distribution p(y)

**2. Importance Weighting:**
- Weight for class i: w_i = p_target(y=i) / p_source(y=i)
- Apply weights during loss computation

**3. Robustness Measures:**
- Check matrix invertibility
- Regularization for near-singular matrices
- Ensure non-negative probabilities

**4. Evaluation:**
- Compare corrected vs uncorrected performance
- Monitor distribution estimation accuracy

## Related Concepts
- Linear Algebra
- Confusion Matrix Analysis
- Weighted Learning
- Label Distribution Estimation