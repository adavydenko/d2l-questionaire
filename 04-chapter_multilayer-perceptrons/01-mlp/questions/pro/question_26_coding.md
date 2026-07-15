# Question 26: PyTorch MLP Implementation and Training

## Question Details
- **Question Number:** 26
- **Question Type:** Comprehensive Coding Exercise
- **Difficulty Level:** Medium to Hard (Coding)
- **Learning Objective:** Implement a complete MLP from scratch using PyTorch and demonstrate understanding of training dynamics
- **Estimated Time:** 25 minutes

## Question Text
Implement a complete MLP training pipeline that demonstrates the concepts learned in this chapter. Your implementation should include:

**Part A: MLP Architecture (40% of score)**
1. Create a flexible MLP class that accepts variable architecture specifications
2. Implement proper weight initialization (He initialization for ReLU)
3. Support different activation functions per layer
4. Include dropout for regularization

**Part B: Training Pipeline (40% of score)**
5. Implement a training loop with validation monitoring
6. Include learning rate scheduling
7. Add gradient monitoring and analysis
8. Implement early stopping

**Part C: Comparative Study (20% of score)**
9. Compare different activation functions on a real dataset
10. Analyze training dynamics and provide insights

**Dataset:** Use the built-in sklearn digits dataset (8x8 grayscale images, 10 classes)

**Requirements:**
- Use only PyTorch primitives (no nn.Sequential)
- Include comprehensive logging and visualization
- Demonstrate at least 3 different activation functions
- Report mean and standard deviation of final validation accuracy across at least 5 independent random seeds per activation function; "statistical significance" here means reporting these summary statistics and noting whether the mean accuracy ranges overlap, NOT running a formal hypothesis test

## Correct Answer

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Tuple, Optional
import time
from collections import defaultdict
import seaborn as sns

class FlexibleMLP(nn.Module):
    """
    Flexible MLP implementation with configurable architecture
    """
    def __init__(self, 
                 input_size: int,
                 hidden_sizes: List[int],
                 output_size: int,
                 activations: List[str],
                 dropout_rates: List[float] = None,
                 use_batch_norm: bool = False):
        """
        Args:
            input_size: Number of input features
            hidden_sizes: List of hidden layer sizes
            output_size: Number of output classes
            activations: List of activation functions ('relu', 'tanh', 'sigmoid', 'leaky_relu')
            dropout_rates: Dropout rates for each layer (None for no dropout)
            use_batch_norm: Whether to use batch normalization
        """
        super(FlexibleMLP, self).__init__()
        
        self.layers = nn.ModuleList()
        self.activations = activations
        self.dropout_rates = dropout_rates or [0.0] * len(hidden_sizes)
        self.use_batch_norm = use_batch_norm
        
        # Create layer sizes list
        layer_sizes = [input_size] + hidden_sizes + [output_size]
        
        # Create layers
        for i in range(len(layer_sizes) - 1):
            layer = nn.Linear(layer_sizes[i], layer_sizes[i + 1])
            
            # Initialize weights based on activation function
            if i < len(activations):
                if activations[i] in ['relu', 'leaky_relu']:
                    # He initialization for ReLU variants
                    nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                elif activations[i] in ['tanh', 'sigmoid']:
                    # Xavier initialization for saturating activations
                    nn.init.xavier_normal_(layer.weight)
            else:
                # Output layer - Xavier initialization
                nn.init.xavier_normal_(layer.weight)
            
            # Initialize biases to zero
            nn.init.zeros_(layer.bias)
            
            self.layers.append(layer)
        
        # Batch normalization layers (for hidden layers only)
        if self.use_batch_norm:
            self.batch_norms = nn.ModuleList([
                nn.BatchNorm1d(size) for size in hidden_sizes
            ])
        
        # Dropout layers
        self.dropouts = nn.ModuleList([
            nn.Dropout(rate) for rate in self.dropout_rates
        ])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers[:-1]):  # All but output layer
            x = layer(x)
            
            # Apply batch normalization
            if self.use_batch_norm:
                x = self.batch_norms[i](x)
            
            # Apply activation function
            if i < len(self.activations):
                x = self._apply_activation(x, self.activations[i])
            
            # Apply dropout
            if i < len(self.dropouts):
                x = self.dropouts[i](x)
        
        # Output layer (no activation, will apply softmax in loss)
        x = self.layers[-1](x)
        return x
    
    def _apply_activation(self, x: torch.Tensor, activation: str) -> torch.Tensor:
        """Apply specified activation function"""
        if activation == 'relu':
            return F.relu(x)
        elif activation == 'tanh':
            return torch.tanh(x)
        elif activation == 'sigmoid':
            return torch.sigmoid(x)
        elif activation == 'leaky_relu':
            return F.leaky_relu(x, negative_slope=0.01)
        else:
            raise ValueError(f"Unknown activation function: {activation}")
    
    def get_gradient_norms(self) -> Dict[str, float]:
        """Get gradient norms for each layer"""
        grad_norms = {}
        for i, layer in enumerate(self.layers):
            if layer.weight.grad is not None:
                grad_norm = layer.weight.grad.norm().item()
                grad_norms[f'layer_{i+1}'] = grad_norm
        return grad_norms

class MLPTrainer:
    """
    Comprehensive MLP training pipeline
    """
    def __init__(self, 
                 model: FlexibleMLP,
                 device: torch.device = None):
        self.model = model
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Training history
        self.history = defaultdict(list)
        
    def train(self,
              train_loader: torch.utils.data.DataLoader,
              val_loader: torch.utils.data.DataLoader,
              epochs: int = 100,
              learning_rate: float = 0.001,
              patience: int = 10,
              min_delta: float = 1e-4) -> Dict:
        """
        Train the MLP with comprehensive monitoring
        """
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        criterion = nn.CrossEntropyLoss()
        
        best_val_loss = float('inf')
        patience_counter = 0
        start_time = time.time()
        
        for epoch in range(epochs):
            # Training phase
            train_loss, train_acc = self._train_epoch(train_loader, optimizer, criterion)
            
            # Validation phase
            val_loss, val_acc = self._validate_epoch(val_loader, criterion)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]['lr']
            
            # Gradient analysis
            grad_norms = self.model.get_gradient_norms()
            avg_grad_norm = np.mean(list(grad_norms.values())) if grad_norms else 0
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(current_lr)
            self.history['avg_grad_norm'].append(avg_grad_norm)
            self.history['grad_norms'].append(grad_norms.copy())
            
            # Early stopping check
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                self.best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
            
            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}/{epochs}: "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.3f}, "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.3f}, "
                      f"LR: {current_lr:.2e}, Grad: {avg_grad_norm:.2e}")
            
            # Early stopping
            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
        
        training_time = time.time() - start_time
        
        # Load best model
        if hasattr(self, 'best_model_state'):
            self.model.load_state_dict(self.best_model_state)
        
        return {
            'epochs_trained': epoch + 1,
            'best_val_loss': best_val_loss,
            'final_val_acc': self.history['val_acc'][-1],
            'training_time': training_time,
            'history': dict(self.history)
        }
    
    def _train_epoch(self, train_loader, optimizer, criterion):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, targets) in enumerate(train_loader):
            data, targets = data.to(self.device), targets.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(data)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        
        return total_loss / len(train_loader), correct / total
    
    def _validate_epoch(self, val_loader, criterion):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, targets in val_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                outputs = self.model(data)
                loss = criterion(outputs, targets)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        return total_loss / len(val_loader), correct / total

def load_and_prepare_data(test_size: float = 0.2, batch_size: int = 64) -> Tuple:
    """
    Load and prepare the digits dataset
    """
    # Load data
    digits = load_digits()
    X, y = digits.data, digits.target
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Convert to tensors
    X_train = torch.FloatTensor(X_train)
    X_test = torch.FloatTensor(X_test)
    y_train = torch.LongTensor(y_train)
    y_test = torch.LongTensor(y_test)
    
    # Create data loaders
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    test_dataset = torch.utils.data.TensorDataset(X_test, y_test)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )
    
    return train_loader, test_loader, X.shape[1], len(np.unique(y))

def compare_activation_functions(seeds: List[int] = None):
    """
    Compare different activation functions on the digits dataset.
    Each activation config is trained with multiple seeds; results are
    reported as mean ± std of final validation accuracy so that
    variability across runs can be assessed without a formal test.
    """
    if seeds is None:
        seeds = [42, 123, 7, 2024, 999]  # At least 5 seeds required

    # Load data (split is fixed by stratify + random_state in loader)
    train_loader, test_loader, input_size, num_classes = load_and_prepare_data()
    
    # Define activation functions to compare
    activation_configs = {
        'ReLU': ['relu', 'relu'],
        'Tanh': ['tanh', 'tanh'],
        'Sigmoid': ['sigmoid', 'sigmoid'],
        'Leaky ReLU': ['leaky_relu', 'leaky_relu'],
        'Mixed (ReLU-Tanh)': ['relu', 'tanh']
    }
    
    results = {}
    
    print("Comparing Activation Functions on Digits Dataset")
    print(f"Running each configuration with {len(seeds)} seeds: {seeds}")
    print("=" * 60)
    
    for name, activations in activation_configs.items():
        print(f"\nTraining with {name} activation...")
        seed_accs = []
        seed_results = []

        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)

            # Create model
            model = FlexibleMLP(
                input_size=input_size,
                hidden_sizes=[128, 64],
                output_size=num_classes,
                activations=activations,
                dropout_rates=[0.3, 0.2],
                use_batch_norm=True
            )
            
            # Train model
            trainer = MLPTrainer(model)
            result = trainer.train(
                train_loader=train_loader,
                val_loader=test_loader,
                epochs=100,
                learning_rate=0.001,
                patience=15
            )
            seed_accs.append(result['final_val_acc'])
            seed_results.append(result)

        mean_acc = float(np.mean(seed_accs))
        std_acc = float(np.std(seed_accs))
        results[name] = {
            'mean_val_acc': mean_acc,
            'std_val_acc': std_acc,
            'seed_accs': seed_accs,
            # Use the last seed's history for curve plots
            'history': seed_results[-1]['history'],
            'training_time': seed_results[-1]['training_time'],
            'epochs_trained': seed_results[-1]['epochs_trained'],
            'final_val_acc': mean_acc,
        }
        
        print(f"Validation Accuracy: {mean_acc:.4f} ± {std_acc:.4f} over {len(seeds)} seeds")
        print(f"Training Time (last run): {seed_results[-1]['training_time']:.2f} seconds")
    
    # Visualize results
    plot_comparison_results(results)
    
    return results

def plot_comparison_results(results: Dict):
    """
    Plot comprehensive comparison of activation function results
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Activation Function Comparison on Digits Dataset', fontsize=16, fontweight='bold')
    
    # Plot 1: Final accuracies
    names = list(results.keys())
    accuracies = [results[name]['final_val_acc'] for name in names]
    
    bars = axes[0, 0].bar(names, accuracies, alpha=0.7, color='skyblue')
    axes[0, 0].set_title('Final Validation Accuracy')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height + 0.005,
                        f'{acc:.3f}', ha='center', va='bottom')
    
    # Plot 2: Training times
    times = [results[name]['training_time'] for name in names]
    axes[0, 1].bar(names, times, alpha=0.7, color='lightcoral')
    axes[0, 1].set_title('Training Time (seconds)')
    axes[0, 1].set_ylabel('Time (s)')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Plot 3: Epochs to convergence
    epochs = [results[name]['epochs_trained'] for name in names]
    axes[0, 2].bar(names, epochs, alpha=0.7, color='lightgreen')
    axes[0, 2].set_title('Epochs to Convergence')
    axes[0, 2].set_ylabel('Epochs')
    axes[0, 2].tick_params(axis='x', rotation=45)
    
    # Plot 4: Training curves (loss)
    for name in names:
        history = results[name]['history']
        axes[1, 0].plot(history['val_loss'], label=name, linewidth=2)
    axes[1, 0].set_title('Validation Loss Curves')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 5: Training curves (accuracy)
    for name in names:
        history = results[name]['history']
        axes[1, 1].plot(history['val_acc'], label=name, linewidth=2)
    axes[1, 1].set_title('Validation Accuracy Curves')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Plot 6: Average gradient norms
    for name in names:
        history = results[name]['history']
        if history['avg_grad_norm']:
            axes[1, 2].plot(history['avg_grad_norm'], label=name, linewidth=2)
    axes[1, 2].set_title('Average Gradient Norms')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('Gradient Norm')
    axes[1, 2].set_yscale('log')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Statistical analysis (mean ± std across seeds)
    print("\nStatistical Analysis (mean ± std over seeds):")
    print("=" * 50)
    
    stds = [results[name].get('std_val_acc', 0.0) for name in names]
    
    best_accuracy = max(accuracies)
    best_activation = names[accuracies.index(best_accuracy)]
    fastest_training = min(times)
    fastest_activation = names[times.index(fastest_training)]
    
    print(f"Best Mean Accuracy: {best_activation} ({best_accuracy:.4f} ± {results[best_activation].get('std_val_acc', 0.0):.4f})")
    print(f"Fastest Training (last run): {fastest_activation} ({fastest_training:.2f}s)")
    
    # Accuracy ranking with std
    accuracy_ranking = sorted(
        [(name, acc, std) for name, acc, std in zip(names, accuracies, stds)],
        key=lambda x: x[1], reverse=True
    )
    print("\nAccuracy Ranking (mean ± std):")
    for i, (name, acc, std) in enumerate(accuracy_ranking, 1):
        print(f"  {i}. {name}: {acc:.4f} ± {std:.4f}")
    
    print("\nNote: ranges that do not overlap suggest a meaningful difference;")
    print("overlapping ranges indicate results may not be reliably distinct.")

# Main execution
if __name__ == "__main__":
    print("MLP Implementation and Comparative Study")
    print("=" * 50)
    
    # Run comparison study with 5 seeds per activation config
    results = compare_activation_functions(seeds=[42, 123, 7, 2024, 999])
    
    print("\nStudy completed successfully!")
    print("\nKey Insights:")
    print("- ReLU variants typically show faster convergence")
    print("- Tanh may provide more stable training for smaller networks")
    print("- Proper initialization is crucial for all activation functions")
    print("- Mixed activations can sometimes provide benefits")
    print("- Mean ± std accuracy across seeds reveals whether differences are consistent or seed-dependent")
```

## Detailed Explanation

**Assessment Criteria:**

**Part A - MLP Architecture (40 points):**

**Class Design (15 points):**
- **Excellent (13-15):** Flexible, well-structured class with proper inheritance
- **Good (11-12):** Good structure with minor issues
- **Satisfactory (8-10):** Basic functionality with some limitations
- **Poor (0-7):** Major structural problems

**Weight Initialization (10 points):**
- **Excellent (9-10):** Proper initialization based on activation functions
- **Good (7-8):** Generally correct initialization
- **Satisfactory (5-6):** Basic initialization
- **Poor (0-4):** Poor or missing initialization

**Feature Implementation (15 points):**
- **Excellent (13-15):** All features (dropout, batch norm, multiple activations) properly implemented
- **Good (11-12):** Most features implemented correctly
- **Satisfactory (8-10):** Some features implemented
- **Poor (0-7):** Few or poorly implemented features

**Part B - Training Pipeline (40 points):**

**Training Loop (15 points):**
- **Excellent (13-15):** Comprehensive training with validation, monitoring
- **Good (11-12):** Good training loop with minor issues
- **Satisfactory (8-10):** Basic training functionality
- **Poor (0-7):** Poor or incomplete training

**Advanced Features (15 points):**
- **Excellent (13-15):** Learning rate scheduling, early stopping, gradient monitoring
- **Good (11-12):** Most advanced features implemented
- **Satisfactory (8-10):** Some advanced features
- **Poor (0-7):** Few or no advanced features

**Logging and Monitoring (10 points):**
- **Excellent (9-10):** Comprehensive logging and visualization
- **Good (7-8):** Good monitoring capabilities
- **Satisfactory (5-6):** Basic monitoring
- **Poor (0-4):** Poor or missing monitoring

**Part C - Comparative Study (20 points):**

**Experimental Design (10 points):**
- **Excellent (9-10):** Well-designed comparison with proper controls
- **Good (7-8):** Good experimental setup
- **Satisfactory (5-6):** Basic comparison
- **Poor (0-4):** Poor experimental design

**Analysis and Insights (10 points):**
- **Excellent (9-10):** Deep insights with statistical analysis
- **Good (7-8):** Good analysis with some insights
- **Satisfactory (5-6):** Basic analysis
- **Poor (0-4):** Superficial or missing analysis

**Key Learning Outcomes:**

**Technical Implementation:**
- Custom PyTorch module development
- Training pipeline implementation
- Gradient computation and monitoring
- Data preprocessing and loading

**Deep Learning Concepts:**
- Activation function comparison
- Training dynamics analysis
- Regularization techniques
- Optimization strategies

**Software Engineering:**
- Clean, modular code structure
- Comprehensive logging and monitoring
- Reproducible experiments
- Statistical analysis

## Related Concepts
- PyTorch framework
- Neural network training
- Experimental design
- Statistical analysis
- Software engineering

## References
All sections of Chapter 5.1