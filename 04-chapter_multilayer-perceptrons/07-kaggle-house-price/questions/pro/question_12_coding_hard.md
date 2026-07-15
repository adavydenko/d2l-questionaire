# Question 12: Coding - Custom Loss Function Implementation

## Question Details
- **Question Number**: 12
- **Question Type**: Code Implementation
- **Difficulty Level**: Hard
- **Learning Objective**: Implement custom loss functions for house price prediction
- **Estimated Time**: 18 minutes

## Question Text
The standard MSE loss on log prices works well, but sometimes we want more sophisticated loss functions. Implement two custom loss functions for house price prediction:

1. **Asymmetric Loss**: Penalize under-predictions more heavily than over-predictions (important for real estate pricing)
2. **Quantile Loss**: Enable prediction of different quantiles (e.g., conservative vs optimistic estimates)

```python
import torch
import torch.nn as nn

class AsymmetricLoss(nn.Module):
    def __init__(self, alpha=0.7):
        """
        Asymmetric loss function based on weighted squared errors.

        The loss is defined as:
            L = mean( alpha * r^2  if r >= 0  else  (1-alpha) * r^2 )
        where r = y_true - y_pred (positive r means under-prediction).

        Args:
            alpha: weight for under-predictions (alpha > 0.5 penalizes under-predictions more);
                   the complementary weight (1-alpha) is applied to over-predictions.
        """
        super(AsymmetricLoss, self).__init__()
        # TODO: Implement initialization
        pass
    
    def forward(self, y_pred, y_true):
        """
        Compute asymmetric loss.

        Args:
            y_pred: predicted values (log scale)
            y_true: true values (log scale)

        Returns:
            loss: scalar mean asymmetric squared-error loss
        """
        # TODO: Implement asymmetric loss using squared residuals.
        # Hint: compute r = y_true - y_pred; apply weight alpha when r >= 0
        #       and weight (1 - alpha) when r < 0, then square each term and average.
        pass

class QuantileLoss(nn.Module):
    def __init__(self, quantile=0.5):
        """
        Quantile loss function.
        
        Args:
            quantile: target quantile (0.5 = median, 0.9 = 90th percentile)
        """
        super(QuantileLoss, self).__init__()
        # TODO: Implement initialization
        pass
    
    def forward(self, y_pred, y_true):
        """
        Compute quantile loss.
        
        Args:
            y_pred: predicted values
            y_true: true values
        
        Returns:
            loss: quantile loss value
        """
        # TODO: Implement quantile loss
        # Hint: L(y,ŷ) = max(τ(y-ŷ), (τ-1)(y-ŷ)) where τ is quantile
        pass

# Bonus: Implement a combined loss function
class CombinedLoss(nn.Module):
    def __init__(self, mse_weight=0.5, asymmetric_weight=0.3, quantile_weight=0.2):
        # TODO: Implement combined loss
        pass
```

## Answer
**Complete Solution:**

```python
import torch
import torch.nn as nn

class AsymmetricLoss(nn.Module):
    def __init__(self, alpha=0.7):
        """
        Asymmetric loss function.
        
        Args:
            alpha: weight for under-predictions (alpha > 0.5 penalizes under-predictions more)
        """
        super(AsymmetricLoss, self).__init__()
        self.alpha = alpha
        self.beta = 1 - alpha
    
    def forward(self, y_pred, y_true):
        """
        Compute asymmetric loss.
        
        Args:
            y_pred: predicted values (log scale)
            y_true: true values (log scale)
        
        Returns:
            loss: asymmetric loss value
        """
        # Calculate residuals
        residuals = y_true - y_pred
        
        # Apply asymmetric weights
        # Under-predictions (residuals > 0) get weight alpha
        # Over-predictions (residuals < 0) get weight beta
        loss = torch.where(
            residuals >= 0,
            self.alpha * residuals ** 2,
            self.beta * residuals ** 2
        )
        
        return torch.mean(loss)

class QuantileLoss(nn.Module):
    def __init__(self, quantile=0.5):
        """
        Quantile loss function.
        
        Args:
            quantile: target quantile (0.5 = median, 0.9 = 90th percentile)
        """
        super(QuantileLoss, self).__init__()
        self.quantile = quantile
    
    def forward(self, y_pred, y_true):
        """
        Compute quantile loss.
        
        Args:
            y_pred: predicted values
            y_true: true values
        
        Returns:
            loss: quantile loss value
        """
        # Calculate residuals
        residuals = y_true - y_pred
        
        # Quantile loss: max(τ(y-ŷ), (τ-1)(y-ŷ))
        loss = torch.where(
            residuals >= 0,
            self.quantile * residuals,
            (self.quantile - 1) * residuals
        )
        
        return torch.mean(loss)

class CombinedLoss(nn.Module):
    def __init__(self, mse_weight=0.5, asymmetric_weight=0.3, quantile_weight=0.2, 
                 alpha=0.7, quantile=0.5):
        """
        Combined loss function using multiple loss components.
        
        Args:
            mse_weight: weight for MSE loss
            asymmetric_weight: weight for asymmetric loss
            quantile_weight: weight for quantile loss
            alpha: parameter for asymmetric loss
            quantile: parameter for quantile loss
        """
        super(CombinedLoss, self).__init__()
        self.mse_weight = mse_weight
        self.asymmetric_weight = asymmetric_weight
        self.quantile_weight = quantile_weight
        
        # Initialize component losses
        self.mse_loss = nn.MSELoss()
        self.asymmetric_loss = AsymmetricLoss(alpha)
        self.quantile_loss = QuantileLoss(quantile)
        
        # Normalize weights
        total_weight = mse_weight + asymmetric_weight + quantile_weight
        self.mse_weight /= total_weight
        self.asymmetric_weight /= total_weight
        self.quantile_weight /= total_weight
    
    def forward(self, y_pred, y_true):
        """
        Compute combined loss.
        
        Args:
            y_pred: predicted values
            y_true: true values
        
        Returns:
            loss: combined loss value
            loss_components: dictionary of individual loss components
        """
        # Compute individual losses
        mse = self.mse_loss(y_pred, y_true)
        asymmetric = self.asymmetric_loss(y_pred, y_true)
        quantile = self.quantile_loss(y_pred, y_true)
        
        # Combine losses
        combined_loss = (self.mse_weight * mse + 
                        self.asymmetric_weight * asymmetric + 
                        self.quantile_weight * quantile)
        
        # Return loss and components for monitoring
        loss_components = {
            'mse': mse.item(),
            'asymmetric': asymmetric.item(),
            'quantile': quantile.item(),
            'combined': combined_loss.item()
        }
        
        return combined_loss, loss_components

# Additional: Huber loss for robustness to outliers
class HuberLoss(nn.Module):
    def __init__(self, delta=1.0):
        """
        Huber loss for robust regression.
        
        Args:
            delta: threshold for switching between L2 and L1 loss
        """
        super(HuberLoss, self).__init__()
        self.delta = delta
    
    def forward(self, y_pred, y_true):
        residuals = torch.abs(y_true - y_pred)
        
        # Use L2 loss for small residuals, L1 for large ones
        loss = torch.where(
            residuals <= self.delta,
            0.5 * residuals ** 2,
            self.delta * residuals - 0.5 * self.delta ** 2
        )
        
        return torch.mean(loss)

# Example usage and training function
def train_with_custom_loss(model, train_loader, loss_fn, optimizer, num_epochs=10):
    """
    Training function that works with custom loss functions.
    """
    model.train()
    
    for epoch in range(num_epochs):
        total_loss = 0
        loss_components_sum = {}
        
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            
            outputs = model(batch_X)
            
            # Handle different loss function return types
            if isinstance(loss_fn, CombinedLoss):
                loss, loss_components = loss_fn(outputs, batch_y)
                
                # Accumulate loss components
                for key, value in loss_components.items():
                    if key not in loss_components_sum:
                        loss_components_sum[key] = 0
                    loss_components_sum[key] += value
            else:
                loss = loss_fn(outputs, batch_y)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        # Print epoch results
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.6f}")
        
        if loss_components_sum:
            print("Loss Components:")
            for key, value in loss_components_sum.items():
                avg_component = value / len(train_loader)
                print(f"  {key}: {avg_component:.6f}")

# Example usage:
# asymmetric_loss = AsymmetricLoss(alpha=0.8)  # Penalize under-predictions more
# quantile_loss = QuantileLoss(quantile=0.9)   # Predict 90th percentile
# combined_loss = CombinedLoss(mse_weight=0.4, asymmetric_weight=0.4, quantile_weight=0.2)
```

## Explanation

### AsymmetricLoss Implementation:
- **Purpose**: Penalize under-predictions more than over-predictions
- **Use Case**: Real estate where under-pricing is more costly than over-pricing
- **Key Feature**: `alpha > 0.5` makes under-predictions (positive residuals) more expensive

### QuantileLoss Implementation:
- **Purpose**: Predict specific quantiles instead of just the mean
- **Use Case**: Conservative estimates (10th percentile) or optimistic estimates (90th percentile)
- **Mathematical Form**: Implements the pinball loss function

### CombinedLoss Features:
- **Multi-objective**: Balances different aspects of prediction quality
- **Monitoring**: Returns individual loss components for analysis
- **Flexibility**: Adjustable weights for different loss components

### Advanced Considerations:
- **Hyperparameter Tuning**: Loss function parameters need validation-based optimization
- **Scale Sensitivity**: Different losses may have different scales, requiring weight adjustment
- **Interpretability**: More complex losses make model behavior harder to understand

## Related Concepts
- Custom loss function implementation
- Multi-objective optimization
- Quantile regression
- Robust loss functions
- Real estate domain considerations