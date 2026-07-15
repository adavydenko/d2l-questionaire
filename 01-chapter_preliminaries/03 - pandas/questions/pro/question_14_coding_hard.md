# Question 14 - Coding Exercise (Hard)

## **Question Details**
- **Question Number:** 14
- **Question Type:** Advanced Implementation Challenge
- **Difficulty Level:** Hard
- **Learning Objective:** Implement a robust preprocessing pipeline with error handling and multiple framework support
- **Estimated Time:** 35 minutes

**Scope note:** Advanced implementation question extending well beyond the pandas tutorial chapter (production class design, multi-framework dispatch, type hints, logging, preprocessing statistics, and reverse one-hot encoding). Intended as a bonus or take-home project item rather than a timed in-class exam question. Requirement 7 (reverse one-hot encoding) may be treated as **(optional bonus)** in a timed setting.

## **Question Text**
Implement a **production-ready preprocessing class** that extends the tutorial's basic approach with robust error handling, validation, and multi-framework support.

**Requirements:**

Your `AdvancedPreprocessor` class should:

1. **Load and validate** CSV data with schema checking
2. **Handle edge cases** (empty datasets, all missing values, invalid data types)
3. **Provide multiple imputation strategies** for numerical data (mean, median, mode)
4. **Support framework selection** (PyTorch, TensorFlow, JAX, NumPy)
5. **Include comprehensive error handling** with informative error messages
6. **Log preprocessing statistics** (missing value ratios, feature counts, etc.)
7. **Provide a method to reverse** one-hot encoding for interpretability

**Implementation Template:**
```python
class AdvancedPreprocessor:
    def __init__(self, numerical_strategy='mean', framework='pytorch'):
        # Your implementation here
        pass
    
    def fit_transform(self, csv_path, target_column, categorical_columns=None):
        # Your implementation here
        pass
    
    def get_preprocessing_stats(self):
        # Your implementation here
        pass
    
    def reverse_categorical_encoding(self, encoded_data):
        # Your implementation here
        pass

# Test your implementation with this data
test_data = '''
Age,Department,Salary,Experience,Performance
25,Engineering,75000,2.5,8.5
,Marketing,65000,1.0,7.2
35,Engineering,,4.0,9.1
28,,58000,1.5,6.8
,Marketing,62000,,8.0
'''
```

**Testing Scenarios:**
- Normal case with mixed missing values
- Edge case with entire column missing
- Invalid numerical strategy
- Different framework outputs

## **Answer**
**Expected Answer:**

```python
import pandas as pd
import numpy as np
import logging
from typing import Optional, List, Dict, Any, Tuple, Union
import warnings

# Framework imports with error handling
try:
    import torch
except ImportError:
    torch = None

try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    from jax import numpy as jnp
except ImportError:
    jnp = None

class AdvancedPreprocessor:
    def __init__(self, numerical_strategy: str = 'mean', framework: str = 'pytorch'):
        """
        Advanced preprocessing pipeline with robust error handling.
        
        Args:
            numerical_strategy: 'mean', 'median', or 'mode' for missing value imputation
            framework: 'pytorch', 'tensorflow', 'jax', or 'numpy'
        """
        self.valid_strategies = ['mean', 'median', 'mode']
        self.valid_frameworks = ['pytorch', 'tensorflow', 'jax', 'numpy']
        
        if numerical_strategy not in self.valid_strategies:
            raise ValueError(f"Invalid strategy '{numerical_strategy}'. Must be one of {self.valid_strategies}")
        
        if framework not in self.valid_frameworks:
            raise ValueError(f"Invalid framework '{framework}'. Must be one of {self.valid_frameworks}")
        
        # Validate framework availability
        if framework == 'pytorch' and torch is None:
            raise ImportError("PyTorch not installed. Install with: pip install torch")
        if framework == 'tensorflow' and tf is None:
            raise ImportError("TensorFlow not installed. Install with: pip install tensorflow")
        if framework == 'jax' and jnp is None:
            raise ImportError("JAX not installed. Install with: pip install jax")
        
        self.numerical_strategy = numerical_strategy
        self.framework = framework
        self.preprocessing_stats = {}
        self.categorical_mappings = {}
        self.original_columns = []
        self.feature_names = []
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def _validate_data(self, data: pd.DataFrame, target_column: str) -> None:
        """Validate input data and target column."""
        if data.empty:
            raise ValueError("Dataset is empty")
        
        if target_column not in data.columns:
            raise ValueError(f"Target column '{target_column}' not found in data. Available columns: {list(data.columns)}")
        
        if len(data.columns) < 2:
            raise ValueError("Dataset must have at least 2 columns (features + target)")
        
        # Check for completely missing columns
        completely_missing = data.columns[data.isnull().all()].tolist()
        if completely_missing:
            warnings.warn(f"Columns with all missing values will be dropped: {completely_missing}")
    
    def _compute_imputation_value(self, series: pd.Series, strategy: str) -> float:
        """Compute imputation value based on strategy."""
        if strategy == 'mean':
            return series.mean()
        elif strategy == 'median':
            return series.median()
        elif strategy == 'mode':
            mode_result = series.mode()
            return mode_result.iloc[0] if not mode_result.empty else series.mean()
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def fit_transform(self, csv_path: str, target_column: str, 
                     categorical_columns: Optional[List[str]] = None) -> Tuple[Any, Any]:
        """
        Load, preprocess, and convert data to specified framework format.
        
        Args:
            csv_path: Path to CSV file or CSV string
            target_column: Name of target column
            categorical_columns: List of categorical column names (auto-detect if None)
        
        Returns:
            Tuple of (features_tensor, targets_tensor)
        """
        try:
            # Load data
            if csv_path.endswith('.csv'):
                data = pd.read_csv(csv_path)
            else:
                # Handle string input (for testing)
                from io import StringIO
                data = pd.read_csv(StringIO(csv_path))
            
            self.logger.info(f"Loaded data with shape {data.shape}")
            
            # Validate data
            self._validate_data(data, target_column)
            
            # Store original info
            self.original_columns = data.columns.tolist()
            
            # Separate features and targets
            feature_columns = [col for col in data.columns if col != target_column]
            inputs = data[feature_columns].copy()
            targets = data[target_column].copy()
            
            # Auto-detect categorical columns if not specified
            if categorical_columns is None:
                categorical_columns = inputs.select_dtypes(include=['object', 'string']).columns.tolist()
            
            self.logger.info(f"Detected categorical columns: {categorical_columns}")
            
            # Store preprocessing statistics BEFORE processing
            self.preprocessing_stats = {
                'original_shape': data.shape,
                'missing_values_before': inputs.isnull().sum().to_dict(),
                'categorical_columns': categorical_columns,
                'numerical_columns': [col for col in inputs.columns if col not in categorical_columns]
            }
            
            # Drop completely missing columns
            completely_missing = inputs.columns[inputs.isnull().all()].tolist()
            if completely_missing:
                inputs = inputs.drop(columns=completely_missing)
                self.logger.warning(f"Dropped completely missing columns: {completely_missing}")
            
            # Handle categorical variables with one-hot encoding
            if categorical_columns:
                # Filter categorical columns that still exist after dropping missing ones
                existing_categorical = [col for col in categorical_columns if col in inputs.columns]
                if existing_categorical:
                    inputs = pd.get_dummies(inputs, columns=existing_categorical, dummy_na=True)
                    
                    # Store categorical mappings for reverse engineering
                    for col in existing_categorical:
                        unique_values = data[col].dropna().unique() if col in data.columns else []
                        self.categorical_mappings[col] = {
                            'unique_values': unique_values,
                            'encoded_columns': [c for c in inputs.columns if c.startswith(f"{col}_")]
                        }
            
            # Handle numerical missing values
            numerical_columns = inputs.select_dtypes(include=[np.number]).columns
            if len(numerical_columns) > 0:
                for col in numerical_columns:
                    if inputs[col].isnull().any():
                        impute_value = self._compute_imputation_value(inputs[col], self.numerical_strategy)
                        inputs[col] = inputs[col].fillna(impute_value)
                        self.logger.info(f"Imputed {col} missing values with {self.numerical_strategy}: {impute_value:.3f}")
            
            # Store final statistics
            self.feature_names = inputs.columns.tolist()
            self.preprocessing_stats.update({
                'final_shape': inputs.shape,
                'missing_values_after': inputs.isnull().sum().to_dict(),
                'feature_names': self.feature_names,
                'target_missing': targets.isnull().sum()
            })
            
            # Handle missing targets
            if targets.isnull().any():
                self.logger.warning(f"Found {targets.isnull().sum()} missing target values. Filling with mean.")
                targets = targets.fillna(targets.mean())
            
            # Convert to specified framework format
            X_tensor = self._convert_to_framework(inputs.to_numpy(dtype=float))
            y_tensor = self._convert_to_framework(targets.to_numpy(dtype=float))
            
            self.logger.info(f"Successfully preprocessed data: X shape {self._get_tensor_shape(X_tensor)}, y shape {self._get_tensor_shape(y_tensor)}")
            
            return X_tensor, y_tensor
            
        except Exception as e:
            self.logger.error(f"Preprocessing failed: {str(e)}")
            raise RuntimeError(f"Preprocessing pipeline failed: {str(e)}") from e
    
    def _convert_to_framework(self, numpy_array: np.ndarray) -> Any:
        """Convert numpy array to specified framework format."""
        if self.framework == 'pytorch':
            return torch.tensor(numpy_array, dtype=torch.float32)
        elif self.framework == 'tensorflow':
            return tf.constant(numpy_array, dtype=tf.float32)
        elif self.framework == 'jax':
            return jnp.array(numpy_array, dtype=jnp.float32)
        elif self.framework == 'numpy':
            return numpy_array.astype(np.float32)
        else:
            raise ValueError(f"Unsupported framework: {self.framework}")
    
    def _get_tensor_shape(self, tensor: Any) -> Tuple:
        """Get shape of tensor regardless of framework."""
        if hasattr(tensor, 'shape'):
            return tuple(tensor.shape)
        else:
            return "Unknown"
    
    def get_preprocessing_stats(self) -> Dict[str, Any]:
        """Get comprehensive preprocessing statistics."""
        if not self.preprocessing_stats:
            raise RuntimeError("No preprocessing has been performed yet. Call fit_transform first.")
        
        stats = self.preprocessing_stats.copy()
        
        # Add summary statistics
        stats['summary'] = {
            'features_before': stats['original_shape'][1] - 1,  # -1 for target
            'features_after': len(self.feature_names),
            'samples': stats['original_shape'][0],
            'missing_ratio_before': sum(stats['missing_values_before'].values()) / (stats['original_shape'][0] * (stats['original_shape'][1] - 1)),
            'missing_ratio_after': sum(stats['missing_values_after'].values()) / (stats['final_shape'][0] * stats['final_shape'][1]) if stats['final_shape'][1] > 0 else 0
        }
        
        return stats
    
    def reverse_categorical_encoding(self, encoded_data: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """
        Reverse one-hot encoding to get original categorical values.
        
        Args:
            encoded_data: One-hot encoded data
        
        Returns:
            DataFrame with original categorical columns restored
        """
        if not self.categorical_mappings:
            self.logger.warning("No categorical mappings found. Was categorical data encoded?")
            return pd.DataFrame(encoded_data) if isinstance(encoded_data, np.ndarray) else encoded_data
        
        if isinstance(encoded_data, np.ndarray):
            encoded_df = pd.DataFrame(encoded_data, columns=self.feature_names)
        else:
            encoded_df = encoded_data.copy()
        
        result_df = encoded_df.copy()
        
        for original_col, mapping in self.categorical_mappings.items():
            encoded_cols = mapping['encoded_columns']
            
            # Find which encoded columns exist in the data
            existing_encoded_cols = [col for col in encoded_cols if col in result_df.columns]
            
            if existing_encoded_cols:
                # Create the reversed categorical column
                reversed_values = []
                
                for idx in range(len(result_df)):
                    # Find which encoded column has value 1 (or highest value)
                    max_col = None
                    max_val = -1
                    
                    for col in existing_encoded_cols:
                        if result_df.loc[idx, col] > max_val:
                            max_val = result_df.loc[idx, col]
                            max_col = col
                    
                    # Extract original category name from encoded column name
                    if max_col and max_val > 0:
                        if max_col.endswith('_nan'):
                            reversed_values.append(np.nan)
                        else:
                            # Extract category name (remove "originalcol_" prefix)
                            category = max_col[len(original_col)+1:]
                            reversed_values.append(category)
                    else:
                        reversed_values.append(np.nan)
                
                # Add the reversed column and remove encoded columns
                result_df[original_col] = reversed_values
                result_df = result_df.drop(columns=existing_encoded_cols)
        
        return result_df

# Test implementation
if __name__ == "__main__":
    # Test data
    test_data = '''
Age,Department,Salary,Experience,Performance
25,Engineering,75000,2.5,8.5
,Marketing,65000,1.0,7.2
35,Engineering,,4.0,9.1
28,,58000,1.5,6.8
,Marketing,62000,,8.0
'''
    
    print("Testing AdvancedPreprocessor...")
    
    # Test 1: Normal preprocessing
    preprocessor = AdvancedPreprocessor(numerical_strategy='mean', framework='numpy')
    
    try:
        X, y = preprocessor.fit_transform(test_data, target_column='Performance')
        print(f"\nSuccessful preprocessing:")
        print(f"X shape: {X.shape}")
        print(f"y shape: {y.shape}")
        print(f"X tensor:\n{X}")
        print(f"y tensor: {y}")
        
        # Test 2: Get statistics
        stats = preprocessor.get_preprocessing_stats()
        print(f"\nPreprocessing Statistics:")
        print(f"Original shape: {stats['original_shape']}")
        print(f"Final shape: {stats['final_shape']}")
        print(f"Missing ratio before: {stats['summary']['missing_ratio_before']:.3f}")
        print(f"Missing ratio after: {stats['summary']['missing_ratio_after']:.3f}")
        
        # Test 3: Reverse encoding
        reversed_df = preprocessor.reverse_categorical_encoding(pd.DataFrame(X, columns=preprocessor.feature_names))
        print(f"\nReversed categorical encoding:")
        print(reversed_df.head())
        
    except Exception as e:
        print(f"Error: {e}")
    
    # Test 4: Error handling
    print("\n\nTesting error handling...")
    try:
        bad_preprocessor = AdvancedPreprocessor(numerical_strategy='invalid')
    except ValueError as e:
        print(f"Caught expected error: {e}")
    
    print("\nAll tests completed!")
```

**Key Features Implemented:**

1. **Comprehensive Validation**: Schema checking, empty dataset handling, missing column detection
2. **Robust Error Handling**: Try-catch blocks, informative error messages, graceful degradation
3. **Multiple Imputation Strategies**: Mean, median, mode with automatic fallback
4. **Multi-Framework Support**: PyTorch, TensorFlow, JAX, NumPy with dependency checking
5. **Detailed Logging**: Processing steps, warnings, and statistics
6. **Reverse Engineering**: Method to convert one-hot encoded data back to categorical
7. **Production Ready**: Type hints, documentation, comprehensive testing

**Expected Output for Test Data:**

Column order after `pd.get_dummies`: Age, Salary, Experience, Department_Engineering, Department_Marketing, Department_nan.

Imputed means (computed from non-missing rows):
- Age: (25 + 35 + 28) / 3 = 29.333
- Salary: (75000 + 65000 + 58000 + 62000) / 4 = 65000.0
- Experience: (2.5 + 1.0 + 4.0 + 1.5) / 4 = 2.25

```
Testing AdvancedPreprocessor...

Successful preprocessing:
X shape: (5, 6)
y shape: (5,)
X tensor:
[[2.5000e+01 7.5000e+04 2.5000e+00 1.0000e+00 0.0000e+00 0.0000e+00]
 [2.9333e+01 6.5000e+04 1.0000e+00 0.0000e+00 1.0000e+00 0.0000e+00]
 [3.5000e+01 6.5000e+04 4.0000e+00 1.0000e+00 0.0000e+00 0.0000e+00]
 [2.8000e+01 5.8000e+04 1.5000e+00 0.0000e+00 0.0000e+00 1.0000e+00]
 [2.9333e+01 6.2000e+04 2.2500e+00 0.0000e+00 1.0000e+00 0.0000e+00]]
y tensor: [8.5 7.2 9.1 6.8 8. ]

Preprocessing Statistics:
Original shape: (5, 5)
Final shape: (5, 6)
Missing ratio before: 0.200
Missing ratio after: 0.000
```

## **Related Concepts/Topics**
- Production-ready code design
- Error handling and validation patterns
- Multi-framework compatibility
- Logging and monitoring
- Reverse engineering of transformations
- Type safety and documentation

## **Industry Application**
This level of robust preprocessing is essential for production ML systems where data quality issues, framework changes, and debugging requirements are common challenges.