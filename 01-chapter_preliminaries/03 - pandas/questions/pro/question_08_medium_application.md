# Question 8 - Application (Medium)

## **Question Details**
- **Question Number:** 8
- **Question Type:** Case Study Analysis
- **Difficulty Level:** Medium
- **Learning Objective:** Analyze and choose appropriate missing value strategies for different scenarios
- **Estimated Time:** 5 minutes

## **Question Text**
A healthcare AI company is building a patient diagnosis model. They have three different datasets with missing value patterns:

**Dataset A:** Medical test results where missing values indicate "test not performed" (meaningful missingness)
**Dataset B:** Patient age data where values are missing due to data entry errors (random missingness)
**Dataset C:** Hospital department codes where some entries are corrupted during data transfer (random missingness)

For each dataset, determine the most appropriate missing value handling strategy based on the tutorial's methods. Explain your reasoning and potential consequences of choosing the wrong approach.

## **Answer**
**Expected Answer:**

**Dataset A - Medical Test Results (Meaningful Missingness):**
- **Strategy:** Use `pd.get_dummies(dummy_na=True)` to treat missing values as their own category
- **Reasoning:** Missing test results carry important information - they indicate that the test was not performed, which could be diagnostically relevant
- **Code:** `processed_data = pd.get_dummies(medical_tests, dummy_na=True)`
- **Consequence of wrong approach:** Using mean imputation would falsely assume tests were performed with average results, losing crucial diagnostic information

**Dataset B - Patient Ages (Random Missingness):**
- **Strategy:** Use `data.fillna(data.mean())` for mean imputation
- **Reasoning:** Age missing due to data entry errors is random, so mean imputation provides a reasonable estimate without introducing bias
- **Code:** `ages_filled = ages.fillna(ages.mean())`
- **Consequence of wrong approach:** Treating missing ages as a separate category would create a false "unknown age" group that has no medical meaning

**Dataset C - Hospital Departments (Random Missingness):**
- **Strategy:** Either deletion of rows with missing departments OR use `pd.get_dummies(dummy_na=False)` and remove the created NaN columns
- **Reasoning:** Corrupted department codes provide no useful information, and creating a "missing department" category could mislead the model
- **Code:** `departments_clean = departments.dropna()` OR `departments_encoded = pd.get_dummies(departments, dummy_na=False)`
- **Consequence of wrong approach:** Treating corrupted data as meaningful could introduce noise and reduce model accuracy

**Key Principle:** The choice depends on whether missingness is **informative** (meaningful) or **random** (uninformative).

## **Related Concepts/Topics**
- Missing data mechanisms (MCAR, MAR, NMAR)
- Domain knowledge in data preprocessing
- Imputation strategies
- Bias introduction through poor handling
- Healthcare data preprocessing challenges

## **Industry Application**
In healthcare AI, improper missing value handling can lead to biased models that provide incorrect diagnoses, making this understanding critical for patient safety.