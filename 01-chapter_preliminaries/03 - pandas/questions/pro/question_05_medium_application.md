# Question 5 - Application (Medium)

## **Question Details**
- **Question Number:** 5
- **Question Type:** Short Answer
- **Difficulty Level:** Medium
- **Learning Objective:** Apply knowledge of missing value handling strategies to a practical scenario
- **Estimated Time:** 4 minutes

## **Question Text**
You are working on a house price prediction model and have a dataset with the following structure:

```
   Bedrooms  Neighborhood   Price
0       3.0         Urban  250000
1       NaN      Suburban  180000
2       4.0           NaN  320000
3       NaN           NaN  210000
4       2.0         Rural  150000
```

Based on the preprocessing techniques covered in the tutorial, explain step-by-step how you would handle the missing values in both the `Bedrooms` (numerical) and `Neighborhood` (categorical) columns. Include the specific pandas methods you would use and justify your approach.

## **Answer**
**Expected Answer:**

**Step 1: Separate inputs and targets**
```python
inputs = data.iloc[:, 0:2]  # Bedrooms and Neighborhood
targets = data.iloc[:, 2]   # Price
```

**Step 2: Handle categorical missing values (Neighborhood)**
```python
inputs = pd.get_dummies(inputs, dummy_na=True)
```
This will create binary columns for each neighborhood type (Urban, Suburban, Rural) plus a `Neighborhood_nan` column for missing values, treating NaN as its own category.

**Step 3: Handle numerical missing values (Bedrooms)**
```python
inputs = inputs.fillna(inputs.mean())
```
This replaces missing bedroom values with the mean number of bedrooms (3.0 in this case).

**Justification:**
- For categorical data (Neighborhood), treating NaN as its own category preserves information about missingness patterns
- For numerical data (Bedrooms), mean imputation is a reasonable heuristic that maintains the overall distribution
- The order matters: apply `get_dummies()` first, then `fillna()` on the resulting numerical columns

## **Related Concepts/Topics**
- Missing value imputation strategies
- Categorical vs numerical data handling
- Mean imputation
- One-hot encoding with missing values
- Data preprocessing pipeline

## **Industry Application**
Real estate datasets commonly have missing values due to incomplete property information. The choice of imputation strategy can significantly impact model performance.