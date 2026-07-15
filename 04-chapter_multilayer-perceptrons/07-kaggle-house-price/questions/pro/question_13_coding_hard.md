# Question 13: Coding - Complete Training Pipeline

## Question Details
- **Question Number**: 13
- **Question Type**: Code Implementation
- **Difficulty Level**: Hard
- **Learning Objective**: Implement a complete end-to-end training pipeline
- **Estimated Time**: 60 minutes

**Scope note:** Advanced synthesis question requiring full implementation of a 6-method class covering data loading, preprocessing, K-fold cross-validation, ensemble prediction, and submission generation. Completing all methods correctly requires an environment where code can be run and tested. Intended as bonus/project work rather than a timed exam item.

## Question Text
Implement a complete training pipeline that combines all the techniques from the chapter. Your pipeline should include data loading, preprocessing, model training with K-fold CV, and final prediction generation.

```python
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, TensorDataset

class HousePricePipeline:
    def __init__(self, k_folds=5, batch_size=64, lr=0.01, num_epochs=10, random_state=42):
        """
        Complete house price prediction pipeline.
        
        Args:
            k_folds: number of folds for cross-validation
            batch_size: batch size for training
            lr: learning rate
            num_epochs: training epochs per fold
            random_state: for reproducibility
        """
        # TODO: Initialize pipeline parameters
        pass
    
    def load_and_preprocess_data(self, train_path, test_path):
        """
        Load and preprocess the house price data.
        
        Args:
            train_path: path to training CSV file
            test_path: path to test CSV file
        
        Returns:
            None (stores processed data internally)
        """
        # TODO: Implement data loading and preprocessing
        pass
    
    def create_model(self, input_size):
        """
        Create a neural network model.
        
        Args:
            input_size: number of input features
        
        Returns:
            model: PyTorch neural network
        """
        # TODO: Implement model creation
        pass
    
    def train_fold(self, X_train_fold, y_train_fold, X_val_fold, y_val_fold):
        """
        Train a single fold.
        
        Args:
            X_train_fold, y_train_fold: training data for this fold
            X_val_fold, y_val_fold: validation data for this fold
        
        Returns:
            model: trained model
            val_loss: validation loss
        """
        # TODO: Implement single fold training
        pass
    
    def cross_validate(self):
        """
        Perform K-fold cross-validation.
        
        Returns:
            models: list of trained models
            avg_val_loss: average validation loss
        """
        # TODO: Implement K-fold cross-validation
        pass
    
    def generate_predictions(self, models):
        """
        Generate final predictions using ensemble of models.
        
        Args:
            models: list of trained models from CV
        
        Returns:
            predictions: final predictions in original scale
        """
        # TODO: Implement ensemble prediction
        pass
    
    def run_pipeline(self, train_path, test_path, output_path='submission.csv'):
        """
        Run the complete pipeline.
        
        Args:
            train_path: path to training data
            test_path: path to test data
            output_path: path for submission file
        
        Returns:
            avg_val_loss: average validation loss from CV
        """
        # TODO: Implement complete pipeline execution
        pass
```

## Answer
**Complete Solution:**

```python
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')

class HousePricePipeline:
    def __init__(self, k_folds=5, batch_size=64, lr=0.01, num_epochs=10, random_state=42):
        """
        Complete house price prediction pipeline.
        
        Args:
            k_folds: number of folds for cross-validation
            batch_size: batch size for training
            lr: learning rate
            num_epochs: training epochs per fold
            random_state: for reproducibility
        """
        self.k_folds = k_folds
        self.batch_size = batch_size
        self.lr = lr
        self.num_epochs = num_epochs
        self.random_state = random_state
        
        # Data storage
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.test_ids = None
        self.scaler = StandardScaler()
        
        # Model storage
        self.input_size = None
        
        # Set random seeds for reproducibility
        torch.manual_seed(random_state)
        np.random.seed(random_state)
    
    def load_and_preprocess_data(self, train_path, test_path):
        """
        Load and preprocess the house price data.
        
        Args:
            train_path: path to training CSV file
            test_path: path to test CSV file
        
        Returns:
            None (stores processed data internally)
        """
        print("Loading data...")
        
        # Load data
        train_data = pd.read_csv(train_path)
        test_data = pd.read_csv(test_path)
        
        # Store test IDs for submission
        self.test_ids = test_data['Id'].values
        
        print(f"Train shape: {train_data.shape}, Test shape: {test_data.shape}")
        
        # Extract features (exclude Id and SalePrice)
        train_features = train_data.drop(['Id', 'SalePrice'], axis=1)
        test_features = test_data.drop(['Id'], axis=1)
        
        # Extract and transform target
        self.y_train = np.log(train_data['SalePrice'].values)
        
        # Combine for consistent preprocessing
        all_features = pd.concat([train_features, test_features], ignore_index=True)
        
        print("Preprocessing features...")
        
        # Handle missing values for numerical features
        numeric_features = all_features.select_dtypes(include=[np.number]).columns
        all_features[numeric_features] = all_features[numeric_features].fillna(
            all_features[numeric_features].mean())
        
        # Standardize numerical features
        all_features[numeric_features] = self.scaler.fit_transform(
            all_features[numeric_features])
        
        # Handle any remaining NaN after standardization
        all_features[numeric_features] = all_features[numeric_features].fillna(0)
        
        # One-hot encode categorical features
        all_features = pd.get_dummies(all_features, dummy_na=True)
        
        # Replace any remaining NaN with 0
        all_features = all_features.fillna(0)
        
        print(f"Final feature count: {all_features.shape[1]}")
        
        # Split back into train and test
        n_train = len(train_features)
        self.X_train = all_features[:n_train].values.astype(np.float32)
        self.X_test = all_features[n_train:].values.astype(np.float32)
        self.input_size = self.X_train.shape[1]
        
        print(f"Preprocessing complete. Features: {self.input_size}")
    
    def create_model(self, input_size):
        """
        Create a neural network model.
        
        Args:
            input_size: number of input features
        
        Returns:
            model: PyTorch neural network
        """
        class HousePriceNet(nn.Module):
            def __init__(self, input_size):
                super(HousePriceNet, self).__init__()
                # Simple 2-layer network
                self.network = nn.Sequential(
                    nn.Linear(input_size, 128),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(64, 1)
                )
            
            def forward(self, x):
                return self.network(x)
        
        return HousePriceNet(input_size)
    
    def train_fold(self, X_train_fold, y_train_fold, X_val_fold, y_val_fold):
        """
        Train a single fold.
        
        Args:
            X_train_fold, y_train_fold: training data for this fold
            X_val_fold, y_val_fold: validation data for this fold
        
        Returns:
            model: trained model
            val_loss: validation loss
        """
        # Create model
        model = self.create_model(self.input_size)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        
        # Create data loaders
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train_fold),
            torch.FloatTensor(y_train_fold).reshape(-1, 1)
        )
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        # Training loop
        model.train()
        for epoch in range(self.num_epochs):
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(torch.FloatTensor(X_val_fold))
            val_targets = torch.FloatTensor(y_val_fold).reshape(-1, 1)
            val_loss = torch.sqrt(criterion(val_outputs, val_targets))
        
        return model, val_loss.item()
    
    def cross_validate(self):
        """
        Perform K-fold cross-validation.
        
        Returns:
            models: list of trained models
            avg_val_loss: average validation loss
        """
        print(f"Starting {self.k_folds}-fold cross-validation...")
        
        kfold = KFold(n_splits=self.k_folds, shuffle=True, random_state=self.random_state)
        
        models = []
        val_losses = []
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(self.X_train)):
            print(f"Training fold {fold + 1}/{self.k_folds}...")
            
            # Split data
            X_train_fold = self.X_train[train_idx]
            y_train_fold = self.y_train[train_idx]
            X_val_fold = self.X_train[val_idx]
            y_val_fold = self.y_train[val_idx]
            
            # Train fold
            model, val_loss = self.train_fold(X_train_fold, y_train_fold, X_val_fold, y_val_fold)
            
            models.append(model)
            val_losses.append(val_loss)
            
            print(f"Fold {fold + 1} validation RMSE: {val_loss:.6f}")
        
        avg_val_loss = np.mean(val_losses)
        print(f"Average validation RMSE: {avg_val_loss:.6f}")
        
        return models, avg_val_loss
    
    def generate_predictions(self, models):
        """
        Generate final predictions using ensemble of models.
        
        Args:
            models: list of trained models from CV
        
        Returns:
            predictions: final predictions in original scale
        """
        print("Generating ensemble predictions...")
        
        X_test_tensor = torch.FloatTensor(self.X_test)
        all_predictions = []
        
        for model in models:
            model.eval()
            with torch.no_grad():
                pred = model(X_test_tensor)
                all_predictions.append(pred.numpy().flatten())
        
        # Average predictions from all models
        log_predictions = np.mean(all_predictions, axis=0)
        
        # Convert back to original scale
        predictions = np.exp(log_predictions)
        
        return predictions
    
    def run_pipeline(self, train_path, test_path, output_path='submission.csv'):
        """
        Run the complete pipeline.
        
        Args:
            train_path: path to training data
            test_path: path to test data
            output_path: path for submission file
        
        Returns:
            avg_val_loss: average validation loss from CV
        """
        print("=== Starting House Price Prediction Pipeline ===")
        
        # Step 1: Load and preprocess data
        self.load_and_preprocess_data(train_path, test_path)
        
        # Step 2: Cross-validation
        models, avg_val_loss = self.cross_validate()
        
        # Step 3: Generate predictions
        predictions = self.generate_predictions(models)
        
        # Step 4: Create submission file
        submission = pd.DataFrame({
            'Id': self.test_ids,
            'SalePrice': predictions
        })
        submission.to_csv(output_path, index=False)
        
        print(f"Submission saved to {output_path}")
        print(f"Final validation RMSE: {avg_val_loss:.6f}")
        print("=== Pipeline Complete ===")
        
        return avg_val_loss

# Example usage:
if __name__ == "__main__":
    # Initialize pipeline
    pipeline = HousePricePipeline(
        k_folds=5,
        batch_size=64,
        lr=0.01,
        num_epochs=20,
        random_state=42
    )
    
    # Run complete pipeline
    # avg_loss = pipeline.run_pipeline(
    #     train_path='train.csv',
    #     test_path='test.csv',
    #     output_path='submission.csv'
    # )
```

## Explanation

### Pipeline Architecture:

1. **Initialization**: Set hyperparameters and random seeds
2. **Data Loading**: Read CSV files and extract features/targets
3. **Preprocessing**: Handle missing values, standardization, one-hot encoding
4. **Cross-Validation**: Train multiple models on different data splits
5. **Ensemble Prediction**: Average predictions from all trained models
6. **Output**: Generate submission file with final predictions

### Key Design Decisions:

- **Neural Network**: 2-layer network with dropout for regularization
- **Consistent Preprocessing**: Train and test processed together
- **Ensemble Strategy**: Simple averaging of model predictions
- **Error Handling**: Graceful handling of missing values and data types
- **Reproducibility**: Fixed random seeds for consistent results

### Production Considerations:
- **Modularity**: Each step is a separate method for easy testing
- **Logging**: Progress updates throughout execution
- **Flexibility**: Configurable hyperparameters
- **Error Handling**: Robust preprocessing pipeline
- **Memory Efficiency**: Batch processing and proper tensor management

## Related Concepts
- End-to-end ML pipeline design
- Object-oriented programming for ML
- PyTorch best practices
- Cross-validation implementation
- Model ensembling
- Production ML considerations