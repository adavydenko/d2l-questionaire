# Question 4 - Foundational (Easy)

## **Question Details**
- **Question Number:** 4
- **Question Type:** Multiple Choice
- **Difficulty Level:** Easy
- **Learning Objective:** Identify the pandas method for one-hot encoding categorical variables
- **Estimated Time:** 2 minutes

## **Question Text**
Which pandas method is used in the tutorial to convert categorical variables into multiple binary columns (one-hot encoding)?

A) `pd.encode_categorical()`
B) `pd.get_dummies()`
C) `pd.one_hot_encode()`
D) `pd.categorical_to_binary()`

## **Answer**
**Correct Answer:** B) `pd.get_dummies()`

## **Detailed Explanation**
**Correct Answer (B):** The tutorial uses `pd.get_dummies()` to perform one-hot encoding on categorical variables. This function converts categorical columns into multiple binary columns, with each unique category becoming its own column containing True/False values.

Example from the tutorial:
```python
inputs = pd.get_dummies(inputs, dummy_na=True)
```

This converts the RoofType column (which contains values like "Slate" and NaN) into separate binary columns:
- `RoofType_Slate` (True where roof type is Slate, False otherwise)
- `RoofType_nan` (True where roof type is missing, False otherwise)

**Why other options are incorrect:**
- **A), C), D):** These are not real pandas methods. The correct method is `get_dummies()`.

**Key feature:** The `dummy_na=True` parameter ensures that missing values (NaN) are treated as their own category rather than being ignored.

## **Related Concepts/Topics**
- One-hot encoding
- Categorical data handling
- Binary encoding
- Missing value treatment
- Feature engineering

## **Industry Application**
One-hot encoding is essential for converting categorical data into numerical format that machine learning algorithms can process.