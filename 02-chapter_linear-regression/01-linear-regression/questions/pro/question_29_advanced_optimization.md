# Question 29: Advanced Optimization Implementation

**Question Type**: Advanced Coding Challenge  
**Difficulty Level**: Hard  
**Learning Objective**: Implement advanced optimization features including regularization, adaptive learning rates, and convergence monitoring  
**Estimated Time**: 90+ minutes (bonus/project scope; this is a take-home or lab exercise, not a timed exam item)  
**Related Concepts**: Regularization, Learning Rate Scheduling, Early Stopping, Cross-Validation, Advanced Optimization

**Scope note:** Advanced synthesis question drawing on material beyond this chapter (full production ML framework implementation with gradient clipping, learning rate schedulers, k-fold cross-validation with per-fold model reinitialization, grid-search hyperparameter tuning, and comprehensive monitoring). Writing production-ready Python at this level requires knowledge of PyTorch internals, scikit-learn model selection APIs, and software engineering patterns not covered in the d2l linear regression chapter. Intended as bonus/project work rather than a timed exam item.

## Question:

Implement a comprehensive linear regression system with advanced optimization features. Your implementation should demonstrate deep understanding of optimization theory and practical ML engineering.

**Requirements:**

1. **Regularized Linear Regression**: Implement both Ridge (L2) and Lasso (L1) regularization
2. **Adaptive Learning Rate**: Implement learning rate scheduling with multiple strategies
3. **Early Stopping**: Monitor validation loss and stop training when overfitting detected
4. **Cross-Validation**: K-fold cross-validation for hyperparameter tuning
5. **Convergence Analysis**: Track and analyze convergence properties
6. **Robust Training**: Handle numerical stability issues and edge cases

**Implementation Challenge:**

Create a `AdvancedLinearRegression` class that supports:
- Multiple regularization types with automatic hyperparameter tuning
- Sophisticated learning rate scheduling
- Early stopping with patience and restoration of best weights
- Comprehensive monitoring and logging
- Cross-validation for model selection

**Starter Template:**

```python
import torch
import torch.nn as nn
import numpy as np
from sklearn.model_selection import KFold
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt

class AdvancedLinearRegression:
    def __init__(self, input_dim: int, regularization: str = 'none', 
                 alpha: float = 0.01):
        """
        Advanced Linear Regression with regularization and optimization features
        
        Args:
            input_dim: Number of input features
            regularization: 'none', 'ridge', 'lasso', or 'elastic'
            alpha: Regularization strength
        """
        # TODO: Implement initialization
        pass
    
    def train(self, X: torch.Tensor, y: torch.Tensor, 
              validation_split: float = 0.2, **kwargs) -> Dict:
        """
        Train with advanced optimization features
        """
        # TODO: Implement training with early stopping, learning rate scheduling
        pass
    
    def cross_validate(self, X: torch.Tensor, y: torch.Tensor, 
                      k_folds: int = 5) -> Dict:
        """
        Perform k-fold cross-validation
        """
        # TODO: Implement cross-validation
        pass
    
    def hyperparameter_tune(self, X: torch.Tensor, y: torch.Tensor) -> Dict:
        """
        Automatic hyperparameter tuning using cross-validation
        """
        # TODO: Implement hyperparameter tuning
        pass

# TODO: Implement comprehensive testing and demonstration
```

**Expected Features:**
- Automatic best hyperparameter selection
- Convergence analysis with visualizations
- Robust handling of ill-conditioned data
- Comprehensive performance metrics
- Production-ready error handling

## Correct Answer:

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.model_selection import KFold, ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from typing import Dict, List, Tuple, Optional, Union
import matplotlib.pyplot as plt
import warnings
from copy import deepcopy
import time

class RegularizedLinear(nn.Module):
    """
    Linear layer with built-in regularization support
    """
    def __init__(self, input_dim: int, output_dim: int = 1):
        super(RegularizedLinear, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        
        # Initialize with Xavier/Glorot initialization
        nn.init.xavier_normal_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)
    
    def l1_penalty(self) -> torch.Tensor:
        """Compute L1 regularization penalty"""
        return torch.sum(torch.abs(self.linear.weight))
    
    def l2_penalty(self) -> torch.Tensor:
        """Compute L2 regularization penalty"""
        return torch.sum(self.linear.weight ** 2)

class EarlyStopping:
    """
    Early stopping utility class
    """
    def __init__(self, patience: int = 10, min_delta: float = 1e-6, 
                 restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = float('inf')
        self.best_weights = None
        self.wait = 0
        self.stopped_epoch = False
    
    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        """
        Check if training should stop
        
        Returns:
            True if training should stop, False otherwise
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = deepcopy(model.state_dict())
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = True
                if self.restore_best_weights and self.best_weights is not None:
                    model.load_state_dict(self.best_weights)
                return True
        return False

class LearningRateScheduler:
    """
    Advanced learning rate scheduling
    """
    def __init__(self, optimizer: optim.Optimizer, strategy: str = 'step', **kwargs):
        self.optimizer = optimizer
        self.strategy = strategy
        
        if strategy == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                optimizer, 
                step_size=kwargs.get('step_size', 30),
                gamma=kwargs.get('gamma', 0.5)
            )
        elif strategy == 'exponential':
            self.scheduler = optim.lr_scheduler.ExponentialLR(
                optimizer,
                gamma=kwargs.get('gamma', 0.95)
            )
        elif strategy == 'plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=kwargs.get('factor', 0.5),
                patience=kwargs.get('patience', 10),
                min_lr=kwargs.get('min_lr', 1e-6)
            )
        elif strategy == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=kwargs.get('T_max', 50)
            )
        else:
            self.scheduler = None
    
    def step(self, val_loss: Optional[float] = None):
        if self.strategy == 'plateau' and val_loss is not None:
            self.scheduler.step(val_loss)
        elif self.scheduler is not None:
            self.scheduler.step()
    
    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]['lr']

class AdvancedLinearRegression:
    """
    Advanced Linear Regression with comprehensive optimization features
    """
    def __init__(self, input_dim: int, regularization: str = 'none', 
                 alpha: float = 0.01, device: str = 'cpu'):
        """
        Initialize Advanced Linear Regression
        
        Args:
            input_dim: Number of input features
            regularization: 'none', 'ridge', 'lasso', or 'elastic'
            alpha: Regularization strength
            device: Device to run computations on
        """
        self.input_dim = input_dim
        self.regularization = regularization
        self.alpha = alpha
        self.device = torch.device(device)
        
        # Initialize model
        self.model = RegularizedLinear(input_dim).to(self.device)
        
        # Training history
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rates': [],
            'epochs': []
        }
        
        # Validation for regularization type
        valid_regularizations = ['none', 'ridge', 'lasso', 'elastic']
        if regularization not in valid_regularizations:
            raise ValueError(f"Regularization must be one of {valid_regularizations}")
    
    def _compute_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute loss with regularization
        """
        # Base MSE loss
        mse_loss = nn.MSELoss()(predictions, targets)
        
        # Add regularization
        if self.regularization == 'ridge':
            reg_loss = self.alpha * self.model.l2_penalty()
        elif self.regularization == 'lasso':
            reg_loss = self.alpha * self.model.l1_penalty()
        elif self.regularization == 'elastic':
            # Elastic net: combine L1 and L2
            l1_ratio = 0.5  # Could be made configurable
            reg_loss = self.alpha * (l1_ratio * self.model.l1_penalty() + 
                                   (1 - l1_ratio) * self.model.l2_penalty())
        else:
            reg_loss = 0.0
        
        return mse_loss + reg_loss
    
    def _prepare_data(self, X: torch.Tensor, y: torch.Tensor, 
                     validation_split: float = 0.2) -> Tuple[torch.Tensor, ...]:
        """
        Prepare and split data for training
        """
        n_samples = X.shape[0]
        n_val = int(n_samples * validation_split)
        
        # Random permutation for train/val split
        indices = torch.randperm(n_samples)
        train_indices = indices[n_val:]
        val_indices = indices[:n_val]
        
        X_train = X[train_indices].to(self.device)
        y_train = y[train_indices].to(self.device)
        X_val = X[val_indices].to(self.device)
        y_val = y[val_indices].to(self.device)
        
        return X_train, y_train, X_val, y_val
    
    def train(self, X: torch.Tensor, y: torch.Tensor, 
              epochs: int = 100, learning_rate: float = 0.01,
              batch_size: int = 32, validation_split: float = 0.2,
              early_stopping: bool = True, patience: int = 15,
              lr_scheduler: str = 'plateau', verbose: bool = True,
              **kwargs) -> Dict:
        """
        Train the model with advanced optimization features
        
        Args:
            X: Input features
            y: Target values
            epochs: Maximum number of epochs
            learning_rate: Initial learning rate
            batch_size: Batch size for training
            validation_split: Fraction of data for validation
            early_stopping: Whether to use early stopping
            patience: Patience for early stopping
            lr_scheduler: Learning rate scheduling strategy
            verbose: Whether to print training progress
            **kwargs: Additional arguments for schedulers
        
        Returns:
            Dictionary with training history and metrics
        """
        start_time = time.time()
        
        # Prepare data
        X_train, y_train, X_val, y_val = self._prepare_data(X, y, validation_split)
        
        # Initialize optimizer
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Initialize learning rate scheduler
        lr_sched = LearningRateScheduler(optimizer, lr_scheduler, **kwargs)
        
        # Initialize early stopping
        early_stopper = EarlyStopping(patience=patience) if early_stopping else None
        
        # Create data loader
        dataset = torch.utils.data.TensorDataset(X_train, y_train)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Reset training history
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rates': [],
            'epochs': []
        }
        
        # Training loop
        self.model.train()
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Training phase
            epoch_train_losses = []
            
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                
                predictions = self.model(batch_X)
                loss = self._compute_loss(predictions, batch_y)
                
                loss.backward()
                
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                epoch_train_losses.append(loss.item())
            
            # Validation phase
            self.model.eval()
            with torch.no_grad():
                val_predictions = self.model(X_val)
                val_loss = self._compute_loss(val_predictions, y_val)
            self.model.train()
            
            # Record metrics
            avg_train_loss = np.mean(epoch_train_losses)
            val_loss_item = val_loss.item()
            current_lr = lr_sched.get_lr()
            
            self.training_history['train_loss'].append(avg_train_loss)
            self.training_history['val_loss'].append(val_loss_item)
            self.training_history['learning_rates'].append(current_lr)
            self.training_history['epochs'].append(epoch)
            
            # Learning rate scheduling
            lr_sched.step(val_loss_item)
            
            # Early stopping check
            if early_stopper and early_stopper(val_loss_item, self.model):
                if verbose:
                    print(f"Early stopping at epoch {epoch + 1}")
                break
            
            # Progress reporting
            if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
                print(f"Epoch {epoch + 1:4d}/{epochs}: "
                      f"Train Loss: {avg_train_loss:.6f}, "
                      f"Val Loss: {val_loss_item:.6f}, "
                      f"LR: {current_lr:.2e}")
        
        training_time = time.time() - start_time
        
        # Final evaluation
        final_metrics = self._evaluate_model(X_val, y_val)
        
        return {
            'training_history': self.training_history,
            'final_metrics': final_metrics,
            'training_time': training_time,
            'total_epochs': len(self.training_history['epochs']),
            'early_stopped': early_stopper.stopped_epoch if early_stopper else False
        }
    
    def _evaluate_model(self, X: torch.Tensor, y: torch.Tensor) -> Dict:
        """
        Comprehensive model evaluation
        """
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X)
            
            # Convert to numpy for sklearn metrics
            y_true = y.cpu().numpy().flatten()
            y_pred = predictions.cpu().numpy().flatten()
            
            # Compute metrics
            mse = mean_squared_error(y_true, y_pred)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(y_true - y_pred))
            r2 = r2_score(y_true, y_pred)
            
            # Additional metrics
            explained_variance = 1 - np.var(y_true - y_pred) / np.var(y_true)
            
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'explained_variance': explained_variance
        }
    
    def cross_validate(self, X: torch.Tensor, y: torch.Tensor, 
                      k_folds: int = 5, **train_kwargs) -> Dict:
        """
        Perform k-fold cross-validation
        
        Args:
            X: Input features
            y: Target values
            k_folds: Number of folds
            **train_kwargs: Arguments passed to train method
        
        Returns:
            Cross-validation results
        """
        kfold = KFold(n_splits=k_folds, shuffle=True, random_state=42)
        
        cv_results = {
            'fold_scores': [],
            'mean_score': 0.0,
            'std_score': 0.0,
            'fold_training_times': []
        }
        
        X_np = X.numpy()
        y_np = y.numpy()
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(X_np)):
            # Create fold data
            X_fold_train = torch.FloatTensor(X_np[train_idx])
            y_fold_train = torch.FloatTensor(y_np[train_idx])
            X_fold_val = torch.FloatTensor(X_np[val_idx])
            y_fold_val = torch.FloatTensor(y_np[val_idx])
            
            # Reset model for each fold
            self.model = RegularizedLinear(self.input_dim).to(self.device)
            
            # Train on fold
            start_time = time.time()
            train_result = self.train(
                X_fold_train, y_fold_train, 
                validation_split=0.0,  # Don't split further
                verbose=False,
                **train_kwargs
            )
            fold_time = time.time() - start_time
            
            # Evaluate on validation set
            fold_metrics = self._evaluate_model(X_fold_val, y_fold_val)
            
            cv_results['fold_scores'].append(fold_metrics['r2'])
            cv_results['fold_training_times'].append(fold_time)
            
            print(f"Fold {fold + 1}/{k_folds}: R² = {fold_metrics['r2']:.4f}, "
                  f"Time = {fold_time:.2f}s")
        
        # Compute summary statistics
        cv_results['mean_score'] = np.mean(cv_results['fold_scores'])
        cv_results['std_score'] = np.std(cv_results['fold_scores'])
        cv_results['mean_training_time'] = np.mean(cv_results['fold_training_times'])
        
        return cv_results
    
    def hyperparameter_tune(self, X: torch.Tensor, y: torch.Tensor, 
                           param_grid: Optional[Dict] = None) -> Dict:
        """
        Automatic hyperparameter tuning using cross-validation
        
        Args:
            X: Input features
            y: Target values
            param_grid: Grid of hyperparameters to search
        
        Returns:
            Best hyperparameters and results
        """
        if param_grid is None:
            param_grid = {
                'alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
                'learning_rate': [0.001, 0.01, 0.1],
                'regularization': ['none', 'ridge', 'lasso']
            }
        
        best_score = -float('inf')
        best_params = None
        all_results = []
        
        print(f"Starting hyperparameter tuning with {len(list(ParameterGrid(param_grid)))} combinations...")
        
        for params in ParameterGrid(param_grid):
            print(f"\nTesting: {params}")
            
            # Update model parameters
            self.alpha = params.get('alpha', self.alpha)
            self.regularization = params.get('regularization', self.regularization)
            
            # Reset model
            self.model = RegularizedLinear(self.input_dim).to(self.device)
            
            try:
                # Cross-validate with current parameters
                cv_results = self.cross_validate(
                    X, y, k_folds=3,  # Use 3-fold for speed
                    learning_rate=params.get('learning_rate', 0.01),
                    epochs=50,  # Fewer epochs for tuning
                    early_stopping=True,
                    patience=10
                )
                
                score = cv_results['mean_score']
                
                result = {
                    'params': params.copy(),
                    'score': score,
                    'score_std': cv_results['std_score'],
                    'training_time': cv_results['mean_training_time']
                }
                all_results.append(result)
                
                print(f"Score: {score:.4f} (+/- {cv_results['std_score']:.4f})")
                
                if score > best_score:
                    best_score = score
                    best_params = params.copy()
                    print(f"New best score: {best_score:.4f}")
                    
            except Exception as e:
                print(f"Error with params {params}: {e}")
                continue
        
        # Set model to best parameters
        if best_params:
            self.alpha = best_params['alpha']
            self.regularization = best_params['regularization']
            self.model = RegularizedLinear(self.input_dim).to(self.device)
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'all_results': all_results
        }
    
    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """
        Make predictions
        """
        self.model.eval()
        with torch.no_grad():
            X = X.to(self.device)
            return self.model(X).cpu()
    
    def plot_training_history(self, figsize: Tuple[int, int] = (15, 5)):
        """
        Visualize training history
        """
        if not self.training_history['epochs']:
            print("No training history available. Train the model first.")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        epochs = self.training_history['epochs']
        
        # Loss curves
        axes[0].plot(epochs, self.training_history['train_loss'], 'b-', label='Training Loss')
        axes[0].plot(epochs, self.training_history['val_loss'], 'r-', label='Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_yscale('log')
        
        # Learning rate
        axes[1].plot(epochs, self.training_history['learning_rates'], 'g-')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Learning Rate')
        axes[1].set_title('Learning Rate Schedule')
        axes[1].grid(True, alpha=0.3)
        axes[1].set_yscale('log')
        
        # Loss difference (overfitting indicator)
        loss_diff = np.array(self.training_history['val_loss']) - np.array(self.training_history['train_loss'])
        axes[2].plot(epochs, loss_diff, 'purple')
        axes[2].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Validation - Training Loss')
        axes[2].set_title('Overfitting Indicator')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# Comprehensive demonstration
def demonstrate_advanced_features():
    """
    Demonstrate all advanced features
    """
    print("=== Advanced Linear Regression Demonstration ===")
    
    # Generate synthetic data with different complexity levels
    torch.manual_seed(42)
    np.random.seed(42)
    
    n_samples = 1000
    n_features = 10
    
    # Create correlated features to test regularization
    X_base = torch.randn(n_samples, n_features // 2)
    X_corr = X_base + 0.1 * torch.randn(n_samples, n_features // 2)
    X = torch.cat([X_base, X_corr], dim=1)
    
    # True relationship with only some features being relevant
    true_weights = torch.zeros(n_features)
    true_weights[:3] = torch.tensor([2.0, -1.5, 0.8])  # Only first 3 features are relevant
    
    y = X @ true_weights + 0.1 * torch.randn(n_samples) + 1.0  # Add bias
    y = y.unsqueeze(1)
    
    print(f"Generated dataset: {n_samples} samples, {n_features} features")
    print(f"True relevant features: {(true_weights != 0).sum().item()}")
    
    # 1. Hyperparameter tuning
    print("\n1. Hyperparameter Tuning")
    print("-" * 30)
    
    model = AdvancedLinearRegression(n_features)
    tuning_results = model.hyperparameter_tune(X, y)
    
    print(f"\nBest parameters: {tuning_results['best_params']}")
    print(f"Best CV score: {tuning_results['best_score']:.4f}")
    
    # 2. Train with best parameters
    print("\n2. Training with Optimal Parameters")
    print("-" * 40)
    
    training_results = model.train(
        X, y,
        epochs=200,
        learning_rate=tuning_results['best_params']['learning_rate'],
        batch_size=64,
        early_stopping=True,
        patience=20,
        lr_scheduler='plateau',
        verbose=True
    )
    
    print(f"\nTraining completed in {training_results['training_time']:.2f} seconds")
    print(f"Total epochs: {training_results['total_epochs']}")
    print(f"Early stopped: {training_results['early_stopped']}")
    
    # 3. Cross-validation with final model
    print("\n3. Cross-Validation Evaluation")
    print("-" * 35)
    
    cv_results = model.cross_validate(X, y, k_folds=5)
    print(f"\nCV R² Score: {cv_results['mean_score']:.4f} (+/- {cv_results['std_score']:.4f})")
    
    # 4. Analyze learned weights vs true weights
    print("\n4. Feature Importance Analysis")
    print("-" * 32)
    
    learned_weights = model.model.linear.weight.data.cpu().numpy().flatten()
    
    print("Feature importance comparison:")
    for i in range(n_features):
        true_w = true_weights[i].item()
        learned_w = learned_weights[i]
        print(f"Feature {i:2d}: True={true_w:6.3f}, Learned={learned_w:6.3f}, "
              f"Error={abs(true_w - learned_w):.3f}")
    
    # 5. Visualize training progress
    print("\n5. Training Visualization")
    print("-" * 25)
    model.plot_training_history()
    
    return model, training_results, cv_results

if __name__ == "__main__":
    # Run comprehensive demonstration
    model, training_results, cv_results = demonstrate_advanced_features()
    
    print("\n=== Demonstration Complete ===")
    print(f"Final model performance: R² = {cv_results['mean_score']:.4f}")
    print(f"Training efficiency: {training_results['total_epochs']} epochs")
    print(f"Regularization used: {model.regularization} (α = {model.alpha})")
```

## Explanation:

**Advanced Features Implemented:**

1. **Regularization Framework:**
   - Ridge (L2): Shrinks coefficients toward zero
   - Lasso (L1): Enforces sparsity, feature selection
   - Elastic Net: Combines L1 and L2 benefits
   - Automatic penalty computation integrated into loss

2. **Adaptive Learning Rate Scheduling:**
   - Step decay: Reduces LR at fixed intervals
   - Exponential decay: Smooth exponential reduction
   - Plateau reduction: Reduces when validation loss plateaus
   - Cosine annealing: Cyclical learning rate changes

3. **Early Stopping Implementation:**
   - Patience-based stopping to prevent overfitting
   - Best weight restoration for optimal performance
   - Configurable minimum improvement threshold
   - Automatic convergence detection

4. **Cross-Validation System:**
   - K-fold cross-validation for robust evaluation
   - Automatic model reinitialization per fold
   - Comprehensive metrics collection
   - Statistical significance assessment

5. **Hyperparameter Tuning:**
   - Grid search over multiple parameters
   - Cross-validation for each combination
   - Automatic best parameter selection
   - Comprehensive results tracking

6. **Production-Ready Features:**
   - Gradient clipping for numerical stability
   - Comprehensive error handling
   - Detailed logging and monitoring
   - Modular, extensible architecture

**Key Learning Outcomes:**

1. **Optimization Theory**: Understanding how different optimization strategies affect convergence
2. **Regularization**: Practical implementation of bias-variance tradeoff management
3. **Model Selection**: Systematic approach to hyperparameter tuning
4. **Production Skills**: Building robust, monitorable ML systems
5. **Performance Analysis**: Comprehensive evaluation and debugging capabilities

**Professional Applications:**
- **Research**: Systematic experimentation framework
- **Production**: Robust model training pipeline
- **Debugging**: Comprehensive monitoring and analysis tools
- **Scalability**: Foundation for more complex model architectures

This implementation demonstrates production-level PyTorch skills and deep understanding of optimization principles that extend far beyond linear regression to all machine learning models.
