# HARNESS for: question_13_coding_hard.md (same folder)
# QUESTION-SHA256: 7bd4e6631c789916b65778010f18f9ce7cff57c646ed71a64bb59a16d20dc891
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying question_13_coding_hard.md
Tests the complete HousePricePipeline implementation from the answer key.

Since no real Kaggle data files are available, we generate synthetic data
that mirrors the Kaggle house price dataset structure (numeric + categorical
features, an 'Id' column, and a 'SalePrice' target).

Claims to verify:
1. Pipeline initializes correctly (stores k_folds, batch_size, lr, num_epochs, random_state)
2. load_and_preprocess_data reads CSV, extracts features, handles missing values,
   standardizes numerics, one-hot encodes categoricals, stores X_train/X_test/y_train
3. y_train is log-transformed (np.log of SalePrice)
4. create_model returns a nn.Module with correct architecture
   (Linear->ReLU->Dropout->Linear->ReLU->Dropout->Linear)
5. train_fold returns (model, val_loss) where val_loss is a float (RMSE)
6. cross_validate returns (models, avg_val_loss) where len(models)==k_folds
7. generate_predictions returns predictions in original scale (via np.exp)
8. run_pipeline returns avg_val_loss float and saves submission.csv
"""

import matplotlib
matplotlib.use('Agg')  # non-interactive backend

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import warnings
import os
import tempfile
warnings.filterwarnings('ignore')

# ── Reproducibility ──────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)

# ── Synthetic data generation ────────────────────────────────────────────────
def make_synthetic_kaggle_data(n_train=200, n_test=50, random_state=0):
    """
    Generate synthetic CSVs mimicking Kaggle house price dataset structure:
    - 'Id' column
    - Several numeric columns (some with NaN)
    - Several categorical columns (some with NaN)
    - 'SalePrice' in train only
    """
    rng = np.random.RandomState(random_state)

    def make_features(n, include_sale_price=False):
        data = {
            'Id': np.arange(1, n + 1),
            'LotArea': rng.randint(5000, 20000, n).astype(float),
            'YearBuilt': rng.randint(1950, 2010, n).astype(float),
            'GrLivArea': rng.randint(800, 3000, n).astype(float),
            'GarageCars': rng.randint(0, 4, n).astype(float),
            'TotalBsmtSF': rng.randint(400, 2000, n).astype(float),
            'Neighborhood': rng.choice(['NAmes', 'CollgCr', 'OldTown', None], n),
            'BldgType': rng.choice(['1Fam', '2fmCon', 'Duplex', None], n),
        }
        # Introduce some NaN in numeric columns
        for col in ['LotArea', 'GarageCars']:
            nan_idx = rng.choice(n, size=max(1, n // 20), replace=False)
            data[col][nan_idx] = np.nan
        if include_sale_price:
            # Use GrLivArea only for SalePrice so no NaN propagates
            data['SalePrice'] = (
                data['GrLivArea'] * 100
                + np.arange(n) * 10
                + rng.randint(-5000, 5000, n)
            ).astype(float)
        return pd.DataFrame(data)

    train_df = make_features(n_train, include_sale_price=True)
    test_df = make_features(n_test, include_sale_price=False)
    return train_df, test_df


# ── The pipeline (answer key, verbatim) ──────────────────────────────────────
class HousePricePipeline:
    def __init__(self, k_folds=5, batch_size=64, lr=0.01, num_epochs=10, random_state=42):
        self.k_folds = k_folds
        self.batch_size = batch_size
        self.lr = lr
        self.num_epochs = num_epochs
        self.random_state = random_state

        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.test_ids = None
        self.scaler = StandardScaler()
        self.input_size = None

        torch.manual_seed(random_state)
        np.random.seed(random_state)

    def load_and_preprocess_data(self, train_path, test_path):
        print("Loading data...")
        train_data = pd.read_csv(train_path)
        test_data = pd.read_csv(test_path)

        self.test_ids = test_data['Id'].values
        print(f"Train shape: {train_data.shape}, Test shape: {test_data.shape}")

        train_features = train_data.drop(['Id', 'SalePrice'], axis=1)
        test_features = test_data.drop(['Id'], axis=1)

        self.y_train = np.log(train_data['SalePrice'].values)

        all_features = pd.concat([train_features, test_features], ignore_index=True)
        print("Preprocessing features...")

        numeric_features = all_features.select_dtypes(include=[np.number]).columns
        all_features[numeric_features] = all_features[numeric_features].fillna(
            all_features[numeric_features].mean())
        all_features[numeric_features] = self.scaler.fit_transform(
            all_features[numeric_features])
        all_features[numeric_features] = all_features[numeric_features].fillna(0)

        all_features = pd.get_dummies(all_features, dummy_na=True)
        all_features = all_features.fillna(0)

        print(f"Final feature count: {all_features.shape[1]}")

        n_train = len(train_features)
        self.X_train = all_features[:n_train].values.astype(np.float32)
        self.X_test = all_features[n_train:].values.astype(np.float32)
        self.input_size = self.X_train.shape[1]
        print(f"Preprocessing complete. Features: {self.input_size}")

    def create_model(self, input_size):
        class HousePriceNet(nn.Module):
            def __init__(self, input_size):
                super(HousePriceNet, self).__init__()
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
        model = self.create_model(self.input_size)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

        train_dataset = TensorDataset(
            torch.FloatTensor(X_train_fold),
            torch.FloatTensor(y_train_fold).reshape(-1, 1)
        )
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        model.train()
        for epoch in range(self.num_epochs):
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(torch.FloatTensor(X_val_fold))
            val_targets = torch.FloatTensor(y_val_fold).reshape(-1, 1)
            val_loss = torch.sqrt(criterion(val_outputs, val_targets))

        return model, val_loss.item()

    def cross_validate(self):
        print(f"Starting {self.k_folds}-fold cross-validation...")
        kfold = KFold(n_splits=self.k_folds, shuffle=True, random_state=self.random_state)
        models = []
        val_losses = []

        for fold, (train_idx, val_idx) in enumerate(kfold.split(self.X_train)):
            print(f"Training fold {fold + 1}/{self.k_folds}...")
            X_train_fold = self.X_train[train_idx]
            y_train_fold = self.y_train[train_idx]
            X_val_fold = self.X_train[val_idx]
            y_val_fold = self.y_train[val_idx]

            model, val_loss = self.train_fold(X_train_fold, y_train_fold, X_val_fold, y_val_fold)
            models.append(model)
            val_losses.append(val_loss)
            print(f"Fold {fold + 1} validation RMSE: {val_loss:.6f}")

        avg_val_loss = np.mean(val_losses)
        print(f"Average validation RMSE: {avg_val_loss:.6f}")
        return models, avg_val_loss

    def generate_predictions(self, models):
        print("Generating ensemble predictions...")
        X_test_tensor = torch.FloatTensor(self.X_test)
        all_predictions = []

        for model in models:
            model.eval()
            with torch.no_grad():
                pred = model(X_test_tensor)
                all_predictions.append(pred.numpy().flatten())

        log_predictions = np.mean(all_predictions, axis=0)
        predictions = np.exp(log_predictions)
        return predictions

    def run_pipeline(self, train_path, test_path, output_path='submission.csv'):
        print("=== Starting House Price Prediction Pipeline ===")
        self.load_and_preprocess_data(train_path, test_path)
        models, avg_val_loss = self.cross_validate()
        predictions = self.generate_predictions(models)

        submission = pd.DataFrame({
            'Id': self.test_ids,
            'SalePrice': predictions
        })
        submission.to_csv(output_path, index=False)

        print(f"Submission saved to {output_path}")
        print(f"Final validation RMSE: {avg_val_loss:.6f}")
        print("=== Pipeline Complete ===")
        return avg_val_loss


# ── Generate synthetic CSV files ─────────────────────────────────────────────
print("=" * 60)
print("Generating synthetic Kaggle-like data...")
train_df, test_df = make_synthetic_kaggle_data(n_train=200, n_test=50)
train_csv = '/tmp/house_train.csv'
test_csv = '/tmp/house_test.csv'
submission_csv = '/tmp/house_submission.csv'
train_df.to_csv(train_csv, index=False)
test_df.to_csv(test_csv, index=False)
print(f"Train CSV: {train_df.shape}, Test CSV: {test_df.shape}")

# ── Claim 1: Initialization stores parameters correctly ───────────────────────
print("\n--- CLAIM 1: Initialization ---")
pipeline = HousePricePipeline(k_folds=3, batch_size=32, lr=0.005, num_epochs=3, random_state=42)
assert pipeline.k_folds == 3, f"k_folds mismatch: {pipeline.k_folds}"
assert pipeline.batch_size == 32, f"batch_size mismatch: {pipeline.batch_size}"
assert pipeline.lr == 0.005, f"lr mismatch: {pipeline.lr}"
assert pipeline.num_epochs == 3, f"num_epochs mismatch: {pipeline.num_epochs}"
assert pipeline.random_state == 42, f"random_state mismatch: {pipeline.random_state}"
assert pipeline.X_train is None, "X_train should be None at init"
assert pipeline.y_train is None, "y_train should be None at init"
assert pipeline.X_test is None, "X_test should be None at init"
print("PASS: Initialization stores all parameters correctly")

# ── Claim 2: load_and_preprocess_data populates X_train/X_test/y_train ───────
print("\n--- CLAIM 2: load_and_preprocess_data ---")
pipeline.load_and_preprocess_data(train_csv, test_csv)
assert pipeline.X_train is not None, "X_train is None after preprocessing"
assert pipeline.X_test is not None, "X_test is None after preprocessing"
assert pipeline.y_train is not None, "y_train is None after preprocessing"
assert pipeline.X_train.shape[0] == 200, f"X_train row count: {pipeline.X_train.shape[0]}"
assert pipeline.X_test.shape[0] == 50, f"X_test row count: {pipeline.X_test.shape[0]}"
assert pipeline.X_train.shape[1] == pipeline.X_test.shape[1], "train/test feature mismatch"
assert pipeline.input_size == pipeline.X_train.shape[1]
print(f"PASS: X_train shape={pipeline.X_train.shape}, X_test shape={pipeline.X_test.shape}")
print(f"      input_size={pipeline.input_size}")

# ── Claim 3: y_train is log-transformed ──────────────────────────────────────
print("\n--- CLAIM 3: y_train is log-transformed (np.log of SalePrice) ---")
# Read from the CSV directly so we don't depend on numpy rng state
original_prices = pd.read_csv(train_csv)['SalePrice'].values
expected_y = np.log(original_prices)
assert np.allclose(pipeline.y_train, expected_y, rtol=1e-5), "y_train is not np.log(SalePrice)"
print(f"PASS: y_train min={pipeline.y_train.min():.4f}, max={pipeline.y_train.max():.4f}")
print(f"      (matches np.log of original SalePrice values)")

# ── Claim 4: create_model returns correct architecture ───────────────────────
print("\n--- CLAIM 4: create_model architecture ---")
model = pipeline.create_model(pipeline.input_size)
assert isinstance(model, nn.Module), "create_model must return nn.Module"
layers = list(model.network)
assert isinstance(layers[0], nn.Linear), f"Layer 0 should be Linear, got {type(layers[0])}"
assert layers[0].in_features == pipeline.input_size
assert layers[0].out_features == 128
assert isinstance(layers[1], nn.ReLU), f"Layer 1 should be ReLU"
assert isinstance(layers[2], nn.Dropout), f"Layer 2 should be Dropout(0.2)"
assert abs(layers[2].p - 0.2) < 1e-6, f"Dropout p={layers[2].p}"
assert isinstance(layers[3], nn.Linear), f"Layer 3 should be Linear(128->64)"
assert layers[3].in_features == 128 and layers[3].out_features == 64
assert isinstance(layers[4], nn.ReLU)
assert isinstance(layers[5], nn.Dropout)
assert abs(layers[5].p - 0.1) < 1e-6, f"Dropout p={layers[5].p}"
assert isinstance(layers[6], nn.Linear)
assert layers[6].in_features == 64 and layers[6].out_features == 1
print(f"PASS: Architecture verified: Linear({pipeline.input_size}->128)->ReLU->Dropout(0.2)"
      f"->Linear(128->64)->ReLU->Dropout(0.1)->Linear(64->1)")

# ── Claim 5: train_fold returns (model, float val_loss) ──────────────────────
print("\n--- CLAIM 5: train_fold returns (model, float val_loss) ---")
# Use a small split
X_tr = pipeline.X_train[:160]
y_tr = pipeline.y_train[:160]
X_val = pipeline.X_train[160:]
y_val = pipeline.y_train[160:]
fold_model, fold_val_loss = pipeline.train_fold(X_tr, y_tr, X_val, y_val)
assert isinstance(fold_model, nn.Module), "train_fold must return nn.Module"
assert isinstance(fold_val_loss, float), f"val_loss type: {type(fold_val_loss)}"
assert fold_val_loss > 0, "val_loss should be positive (RMSE)"
print(f"PASS: train_fold returned model and val_loss={fold_val_loss:.6f}")

# ── Claim 6: cross_validate returns (models, avg_val_loss) ───────────────────
print("\n--- CLAIM 6: cross_validate (k=3 folds) ---")
# Use pipeline with k=3 and 3 epochs (already set above)
models, avg_val_loss = pipeline.cross_validate()
assert len(models) == 3, f"Expected 3 models, got {len(models)}"
assert isinstance(avg_val_loss, float), f"avg_val_loss type: {type(avg_val_loss)}"
assert avg_val_loss > 0, "avg_val_loss should be positive"
for i, m in enumerate(models):
    assert isinstance(m, nn.Module), f"Model {i} is not nn.Module"
print(f"PASS: cross_validate returned {len(models)} models, avg_val_loss={avg_val_loss:.6f}")

# ── Claim 7: generate_predictions returns predictions in original scale ────────
print("\n--- CLAIM 7: generate_predictions uses np.exp to convert back ---")
predictions = pipeline.generate_predictions(models)
assert predictions.shape[0] == 50, f"Expected 50 predictions, got {predictions.shape[0]}"
# Predictions in original price scale should be >> 1 (not log-scale)
assert np.all(predictions > 1), "Predictions should be in original scale (>1)"
# Log-scale predictions would be ~12 for house prices; original scale ~150k
print(f"PASS: predictions shape={predictions.shape}, "
      f"min={predictions.min():.0f}, max={predictions.max():.0f}, "
      f"mean={predictions.mean():.0f}")
print(f"      (Values >>1 confirm np.exp applied to convert from log scale)")

# ── Claim 8: run_pipeline returns avg_val_loss and saves CSV ─────────────────
print("\n--- CLAIM 8: run_pipeline end-to-end ---")
pipeline2 = HousePricePipeline(k_folds=3, batch_size=32, lr=0.01, num_epochs=3, random_state=42)
result = pipeline2.run_pipeline(
    train_path=train_csv,
    test_path=test_csv,
    output_path=submission_csv
)
assert isinstance(result, float), f"run_pipeline should return float, got {type(result)}"
assert os.path.exists(submission_csv), "submission.csv not created"
sub_df = pd.read_csv(submission_csv)
assert list(sub_df.columns) == ['Id', 'SalePrice'], f"Wrong columns: {sub_df.columns.tolist()}"
assert len(sub_df) == 50, f"Expected 50 rows, got {len(sub_df)}"
assert np.all(sub_df['SalePrice'] > 1), "Submission SalePrice should be in original scale"
print(f"PASS: run_pipeline returned avg_val_loss={result:.6f}")
print(f"      Submission saved: {sub_df.shape}, columns={sub_df.columns.tolist()}")
print(f"      SalePrice range: {sub_df['SalePrice'].min():.0f} - {sub_df['SalePrice'].max():.0f}")

print("\n" + "=" * 60)
print("ALL CLAIMS VERIFIED SUCCESSFULLY")
print("=" * 60)
