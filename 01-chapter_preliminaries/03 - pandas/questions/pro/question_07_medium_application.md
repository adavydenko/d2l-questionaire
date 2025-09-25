# Question 7 - Application (Medium)

## **Question Details**
- **Question Number:** 7
- **Question Type:** Problem Solving
- **Difficulty Level:** Medium
- **Learning Objective:** Apply data separation techniques using iloc for supervised learning
- **Estimated Time:** 4 minutes

## **Question Text**
You have loaded a dataset with the following structure using `pd.read_csv()`:

```
   Feature_A  Feature_B  Feature_C  Target_1  Target_2
0        1.5        2.3       'A'      100       200
1        2.1        1.8       'B'      150       250
2        3.2        4.1       'A'      180       300
3        1.9        3.5       'C'      120       220
```

For a supervised learning task, you need to:
1. Separate the first 3 columns as input features
2. Use only `Target_1` as the target variable
3. Handle the categorical feature appropriately

Write the pandas code to accomplish this data preparation, explaining each step based on the tutorial's approach.

## **Answer**
**Expected Answer:**

**Step 1: Separate inputs and targets using iloc**
```python
inputs = data.iloc[:, 0:3]    # First 3 columns (Feature_A, Feature_B, Feature_C)
targets = data.iloc[:, 3]     # Fourth column (Target_1)
```

**Step 2: Handle categorical data in inputs**
```python
inputs = pd.get_dummies(inputs, dummy_na=True)
```

**Step 3: Check for and handle any missing values**
```python
# Check for missing values
print(inputs.isnull().sum())

# If there are missing numerical values, use mean imputation
inputs = inputs.fillna(inputs.mean())
```

**Explanation:**
- `iloc[:, 0:3]` uses integer-location based indexing to select columns 0, 1, and 2 (first 3 columns)
- `iloc[:, 3]` selects the 4th column (index 3) as the single target
- `get_dummies()` converts the categorical Feature_C into binary columns
- The `dummy_na=True` parameter ensures missing categorical values are handled
- `fillna(inputs.mean())` handles any missing numerical values using mean imputation

**Resulting structure after preprocessing:**
```
|   | Feature_A | Feature_B | Feature_C_A | Feature_C_B | Feature_C_C |
|---|-----------|-----------|-------------|-------------|-------------|
| 0 |     1.5   |    2.3    |      1      |      0      |      0      |
| 1 |     2.1   |    1.8    |      0      |      1      |      0      |
| 2 |     3.2   |    4.1    |      1      |      0      |      0      |
| 3 |     1.9   |    3.5    |      0      |      0      |      1      |
```

## **Related Concepts/Topics**
- iloc indexing
- Supervised learning data preparation
- Feature-target separation
- Categorical encoding
- Data preprocessing pipeline

## **Industry Application**
Proper data separation is crucial for avoiding data leakage and ensuring valid model evaluation in production ML systems.