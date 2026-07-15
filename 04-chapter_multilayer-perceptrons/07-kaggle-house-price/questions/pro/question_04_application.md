# Question 4: Application - Data Preprocessing Pipeline

## Question Details
- **Question Number**: 4
- **Question Type**: Short Answer
- **Difficulty Level**: Medium
- **Learning Objective**: Apply knowledge of data preprocessing steps to a scenario
- **Estimated Time**: 8 minutes

## Question Text
You have a new real estate dataset with the following characteristics:
- 2000 training examples with 60 features
- Features include: 40 numerical features, 20 categorical features
- Missing values: 15% of numerical features, 8% of categorical features
- Target variable: Property rental price ranging from $500 to $8000 per month

Describe the complete preprocessing pipeline you would apply to this dataset, following the principles from the Kaggle house price approach. Explain why each step is necessary.

## Answer
**Expected Answer Components:**

### 1. Handle Missing Values
- **Numerical features**: Replace missing values with the mean of each feature
- **Categorical features**: Will be handled automatically in one-hot encoding with `dummy_na=True`
- **Reason**: Prevents models from failing due to NaN values while preserving data distribution

### 2. Feature Standardization (Numerical)
- Apply z-score standardization to the already-cleaned numerical features: `(x - μ) / σ`
- **Reason**: Ensures all numerical features have similar scales (mean=0, std=1), preventing features with larger ranges from dominating the model

### 3. Categorical Encoding
- Apply one-hot encoding using `pd.get_dummies(dummy_na=True)`
- This creates binary columns for each category value
- **Reason**: Converts categorical data into numerical format that machine learning models can process

### 4. Target Variable Transformation
- Apply logarithmic transformation to rental prices
- **Reason**: Rental prices have wide range ($500-$8000), log transformation converts absolute errors to relative errors, making model more fair across price ranges

### 5. Remove Irrelevant Columns
- Remove ID columns or other non-predictive features
- **Reason**: Prevents model from learning spurious patterns

## Related Concepts
- Data preprocessing pipeline
- Feature engineering
- Missing value imputation
- Feature scaling and normalization
- Target variable transformation
- One-hot encoding