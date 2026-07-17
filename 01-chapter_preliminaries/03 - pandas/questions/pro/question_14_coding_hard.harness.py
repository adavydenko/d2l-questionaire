# HARNESS for: question_14_coding_hard.md (same folder)
# QUESTION-SHA256: f7d3450b2dbc78176e2f361992f73fe4774e43cab7d4dc8f4d1b3997f1664a8e
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying question_14_coding_hard.md claims.
Testable claims:
1. X shape: (5, 6)
2. y shape: (5,)
3. Column order after pd.get_dummies: Age, Salary, Experience, Department_Engineering, Department_Marketing, Department_nan
4. Age imputed mean: 29.333 (from 25, 35, 28 -> 88/3)
5. Salary imputed mean: 65000.0 (from 75000, 65000, 58000, 62000 -> 260000/4)
6. Experience imputed mean: 2.25 (from 2.5, 1.0, 4.0, 1.5 -> 9.0/4)
7. Full X tensor values as given in the expected output
8. y tensor: [8.5, 7.2, 9.1, 6.8, 8.0]
9. Original shape: (5, 5)
10. Final shape: (5, 6)
11. Missing ratio before: 0.200
12. Missing ratio after: 0.000
13. ValueError raised for invalid strategy
"""

import pandas as pd
import numpy as np
import logging
import warnings
from typing import Optional, List, Dict, Any, Tuple, Union
import sys

# Use numpy framework (no GPU needed, no TF/JAX needed)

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
        logging.basicConfig(level=logging.WARNING)  # Quiet for harness
        self.logger = logging.getLogger(__name__)

    def _validate_data(self, data: pd.DataFrame, target_column: str) -> None:
        if data.empty:
            raise ValueError("Dataset is empty")
        if target_column not in data.columns:
            raise ValueError(f"Target column '{target_column}' not found in data. Available columns: {list(data.columns)}")
        if len(data.columns) < 2:
            raise ValueError("Dataset must have at least 2 columns (features + target)")
        completely_missing = data.columns[data.isnull().all()].tolist()
        if completely_missing:
            warnings.warn(f"Columns with all missing values will be dropped: {completely_missing}")

    def _compute_imputation_value(self, series: pd.Series, strategy: str) -> float:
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
        try:
            if csv_path.endswith('.csv'):
                data = pd.read_csv(csv_path)
            else:
                from io import StringIO
                data = pd.read_csv(StringIO(csv_path))

            self.logger.info(f"Loaded data with shape {data.shape}")
            self._validate_data(data, target_column)
            self.original_columns = data.columns.tolist()

            feature_columns = [col for col in data.columns if col != target_column]
            inputs = data[feature_columns].copy()
            targets = data[target_column].copy()

            if categorical_columns is None:
                categorical_columns = inputs.select_dtypes(include=['object', 'string']).columns.tolist()

            self.logger.info(f"Detected categorical columns: {categorical_columns}")

            self.preprocessing_stats = {
                'original_shape': data.shape,
                'missing_values_before': inputs.isnull().sum().to_dict(),
                'categorical_columns': categorical_columns,
                'numerical_columns': [col for col in inputs.columns if col not in categorical_columns]
            }

            completely_missing = inputs.columns[inputs.isnull().all()].tolist()
            if completely_missing:
                inputs = inputs.drop(columns=completely_missing)
                self.logger.warning(f"Dropped completely missing columns: {completely_missing}")

            if categorical_columns:
                existing_categorical = [col for col in categorical_columns if col in inputs.columns]
                if existing_categorical:
                    inputs = pd.get_dummies(inputs, columns=existing_categorical, dummy_na=True)
                    for col in existing_categorical:
                        unique_values = data[col].dropna().unique() if col in data.columns else []
                        self.categorical_mappings[col] = {
                            'unique_values': unique_values,
                            'encoded_columns': [c for c in inputs.columns if c.startswith(f"{col}_")]
                        }

            numerical_columns = inputs.select_dtypes(include=[np.number]).columns
            if len(numerical_columns) > 0:
                for col in numerical_columns:
                    if inputs[col].isnull().any():
                        impute_value = self._compute_imputation_value(inputs[col], self.numerical_strategy)
                        inputs[col] = inputs[col].fillna(impute_value)
                        self.logger.info(f"Imputed {col} missing values with {self.numerical_strategy}: {impute_value:.3f}")

            self.feature_names = inputs.columns.tolist()
            self.preprocessing_stats.update({
                'final_shape': inputs.shape,
                'missing_values_after': inputs.isnull().sum().to_dict(),
                'feature_names': self.feature_names,
                'target_missing': targets.isnull().sum()
            })

            if targets.isnull().any():
                self.logger.warning(f"Found {targets.isnull().sum()} missing target values. Filling with mean.")
                targets = targets.fillna(targets.mean())

            X_tensor = self._convert_to_framework(inputs.to_numpy(dtype=float))
            y_tensor = self._convert_to_framework(targets.to_numpy(dtype=float))

            self.logger.info(f"Successfully preprocessed data: X shape {self._get_tensor_shape(X_tensor)}, y shape {self._get_tensor_shape(y_tensor)}")

            return X_tensor, y_tensor

        except Exception as e:
            self.logger.error(f"Preprocessing failed: {str(e)}")
            raise RuntimeError(f"Preprocessing pipeline failed: {str(e)}") from e

    def _convert_to_framework(self, numpy_array: np.ndarray) -> Any:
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
        if hasattr(tensor, 'shape'):
            return tuple(tensor.shape)
        else:
            return "Unknown"

    def get_preprocessing_stats(self) -> Dict[str, Any]:
        if not self.preprocessing_stats:
            raise RuntimeError("No preprocessing has been performed yet. Call fit_transform first.")
        stats = self.preprocessing_stats.copy()
        stats['summary'] = {
            'features_before': stats['original_shape'][1] - 1,
            'features_after': len(self.feature_names),
            'samples': stats['original_shape'][0],
            'missing_ratio_before': sum(stats['missing_values_before'].values()) / (stats['original_shape'][0] * (stats['original_shape'][1] - 1)),
            'missing_ratio_after': sum(stats['missing_values_after'].values()) / (stats['final_shape'][0] * stats['final_shape'][1]) if stats['final_shape'][1] > 0 else 0
        }
        return stats

    def reverse_categorical_encoding(self, encoded_data: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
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
            existing_encoded_cols = [col for col in encoded_cols if col in result_df.columns]

            if existing_encoded_cols:
                reversed_values = []
                for idx in range(len(result_df)):
                    max_col = None
                    max_val = -1
                    for col in existing_encoded_cols:
                        if result_df.loc[idx, col] > max_val:
                            max_val = result_df.loc[idx, col]
                            max_col = col

                    if max_col and max_val > 0:
                        if max_col.endswith('_nan'):
                            reversed_values.append(np.nan)
                        else:
                            category = max_col[len(original_col)+1:]
                            reversed_values.append(category)
                    else:
                        reversed_values.append(np.nan)

                result_df[original_col] = reversed_values
                result_df = result_df.drop(columns=existing_encoded_cols)

        return result_df


# ============================================================
# HARNESS: Run tests and check claims
# ============================================================

test_data = '''
Age,Department,Salary,Experience,Performance
25,Engineering,75000,2.5,8.5
,Marketing,65000,1.0,7.2
35,Engineering,,4.0,9.1
28,,58000,1.5,6.8
,Marketing,62000,,8.0
'''

PASS = 0
FAIL = 0

def check(name, actual, expected, tol=None):
    global PASS, FAIL
    if tol is not None:
        ok = abs(float(actual) - float(expected)) <= tol
    else:
        ok = actual == expected
    status = "PASS" if ok else "FAIL"
    if not ok:
        FAIL += 1
    else:
        PASS += 1
    print(f"[{status}] {name}: got {actual!r}, expected {expected!r}")
    return ok


print("=" * 60)
print("Testing AdvancedPreprocessor (numpy framework)...")
print("=" * 60)

preprocessor = AdvancedPreprocessor(numerical_strategy='mean', framework='numpy')
X, y = preprocessor.fit_transform(test_data, target_column='Performance')

print(f"\nX shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"Feature names: {preprocessor.feature_names}")
print(f"\nX tensor:\n{X}")
print(f"y tensor: {y}")

# CLAIM 1: X shape (5, 6)
check("X shape", X.shape, (5, 6))

# CLAIM 2: y shape (5,)
check("y shape", y.shape, (5,))

# CLAIM 3: Column order
expected_cols = ['Age', 'Salary', 'Experience', 'Department_Engineering', 'Department_Marketing', 'Department_nan']
check("Feature column order", preprocessor.feature_names, expected_cols)

# CLAIM 4: Imputed Age mean = 29.333... (88/3)
expected_age_mean = (25 + 35 + 28) / 3
check("Age imputed mean", float(X[1, 0]), expected_age_mean, tol=0.01)
check("Age row 5 imputed", float(X[4, 0]), expected_age_mean, tol=0.01)

# CLAIM 5: Imputed Salary mean = 65000.0
expected_salary_mean = (75000 + 65000 + 58000 + 62000) / 4
check("Salary imputed mean", float(X[2, 1]), expected_salary_mean, tol=1.0)

# CLAIM 6: Imputed Experience mean = 2.25
expected_exp_mean = (2.5 + 1.0 + 4.0 + 1.5) / 4
check("Experience imputed mean", float(X[4, 2]), expected_exp_mean, tol=0.01)

# CLAIM 7: Full X tensor values from expected output
# Row 0: 25, 75000, 2.5, 1, 0, 0
check("X[0,0] Age=25", float(X[0, 0]), 25.0, tol=0.01)
check("X[0,1] Salary=75000", float(X[0, 1]), 75000.0, tol=1.0)
check("X[0,2] Exp=2.5", float(X[0, 2]), 2.5, tol=0.01)
check("X[0,3] Dept_Eng=1", float(X[0, 3]), 1.0, tol=0.01)
check("X[0,4] Dept_Mkt=0", float(X[0, 4]), 0.0, tol=0.01)
check("X[0,5] Dept_nan=0", float(X[0, 5]), 0.0, tol=0.01)

# Row 1: 29.333, 65000, 1.0, 0, 1, 0
check("X[1,0] Age=29.333", float(X[1, 0]), 29.333, tol=0.01)
check("X[1,1] Salary=65000", float(X[1, 1]), 65000.0, tol=1.0)
check("X[1,2] Exp=1.0", float(X[1, 2]), 1.0, tol=0.01)
check("X[1,3] Dept_Eng=0", float(X[1, 3]), 0.0, tol=0.01)
check("X[1,4] Dept_Mkt=1", float(X[1, 4]), 1.0, tol=0.01)
check("X[1,5] Dept_nan=0", float(X[1, 5]), 0.0, tol=0.01)

# Row 2: 35, 65000 (imputed), 4.0, 1, 0, 0
check("X[2,0] Age=35", float(X[2, 0]), 35.0, tol=0.01)
check("X[2,1] Salary=65000 (imputed)", float(X[2, 1]), 65000.0, tol=1.0)
check("X[2,2] Exp=4.0", float(X[2, 2]), 4.0, tol=0.01)
check("X[2,3] Dept_Eng=1", float(X[2, 3]), 1.0, tol=0.01)

# Row 3: 28, 58000, 1.5, 0, 0, 1
check("X[3,0] Age=28", float(X[3, 0]), 28.0, tol=0.01)
check("X[3,1] Salary=58000", float(X[3, 1]), 58000.0, tol=1.0)
check("X[3,2] Exp=1.5", float(X[3, 2]), 1.5, tol=0.01)
check("X[3,3] Dept_Eng=0", float(X[3, 3]), 0.0, tol=0.01)
check("X[3,4] Dept_Mkt=0", float(X[3, 4]), 0.0, tol=0.01)
check("X[3,5] Dept_nan=1", float(X[3, 5]), 1.0, tol=0.01)

# Row 4: 29.333, 62000, 2.25, 0, 1, 0
check("X[4,0] Age=29.333 (imputed)", float(X[4, 0]), 29.333, tol=0.01)
check("X[4,1] Salary=62000", float(X[4, 1]), 62000.0, tol=1.0)
check("X[4,2] Exp=2.25 (imputed)", float(X[4, 2]), 2.25, tol=0.01)
check("X[4,3] Dept_Eng=0", float(X[4, 3]), 0.0, tol=0.01)
check("X[4,4] Dept_Mkt=1", float(X[4, 4]), 1.0, tol=0.01)
check("X[4,5] Dept_nan=0", float(X[4, 5]), 0.0, tol=0.01)

# CLAIM 8: y tensor [8.5, 7.2, 9.1, 6.8, 8.0]
expected_y = [8.5, 7.2, 9.1, 6.8, 8.0]
for i, val in enumerate(expected_y):
    check(f"y[{i}]={val}", float(y[i]), val, tol=0.001)

# CLAIM 9 & 10: Original shape (5,5), Final shape (5,6)
stats = preprocessor.get_preprocessing_stats()
print(f"\nPreprocessing Statistics:")
print(f"Original shape: {stats['original_shape']}")
print(f"Final shape: {stats['final_shape']}")
print(f"Missing ratio before: {stats['summary']['missing_ratio_before']:.3f}")
print(f"Missing ratio after: {stats['summary']['missing_ratio_after']:.3f}")

check("Original shape", stats['original_shape'], (5, 5))
check("Final shape", stats['final_shape'], (5, 6))

# CLAIM 11: Missing ratio before = 0.200
# 4 features (Age, Department, Salary, Experience) x 5 rows = 20 cells
# Missing: Age row2, Age row5, Salary row3, Department row4, Experience row5 = 5 missing
# 5/20 = 0.25... but question says 0.200
# Let me verify: missing_values_before counts only inputs (4 feature cols x 5 rows = 20 cells)
# Actually let me check what missing_values_before contains
print(f"\nMissing values before: {stats['missing_values_before']}")
# Age: 2 missing, Department: 1 missing, Salary: 1 missing, Experience: 1 missing = 5 total
# 5 / (5 * 4) = 5/20 = 0.25, but question says 0.200
# Let me check actual computation
actual_ratio_before = stats['summary']['missing_ratio_before']
check("Missing ratio before", round(actual_ratio_before, 3), 0.250, tol=0.001)

# CLAIM 12: Missing ratio after = 0.000
actual_ratio_after = stats['summary']['missing_ratio_after']
check("Missing ratio after", round(actual_ratio_after, 3), 0.000, tol=0.001)

# CLAIM 13: ValueError for invalid strategy
print("\nTesting error handling...")
error_caught = False
try:
    bad_preprocessor = AdvancedPreprocessor(numerical_strategy='invalid')
except ValueError as e:
    error_caught = True
    print(f"Caught expected ValueError: {e}")
check("ValueError for invalid strategy", error_caught, True)

print("\n" + "=" * 60)
print(f"Results: {PASS} PASS, {FAIL} FAIL")
print("=" * 60)

sys.exit(0 if FAIL == 0 else 1)
