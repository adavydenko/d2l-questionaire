# Question 2 - Foundational (Easy)

## **Question Details**
- **Question Number:** 2
- **Question Type:** Fill-in-the-blank
- **Difficulty Level:** Easy
- **Learning Objective:** Recall the basic pandas function for reading CSV files
- **Estimated Time:** 1 minute

## **Question Text**
Complete the following code snippet to read a CSV file using pandas:

```python
import pandas as pd
data = pd._________(data_file)
```

## **Answer**
**Correct Answer:** `read_csv`

## **Detailed Explanation**
The `pandas.read_csv()` function is the standard method for reading comma-separated values (CSV) files into a pandas DataFrame. This is one of the most fundamental pandas operations for data loading.

**Key points:**
- `pd.read_csv()` automatically handles many common CSV formatting issues
- It converts "NA" strings to NaN (Not a Number) values automatically
- The function returns a pandas DataFrame object
- This is the starting point for most data preprocessing workflows

The tutorial demonstrates this with:
```python
data = pd.read_csv(data_file)
```

## **Related Concepts/Topics**
- CSV file format
- pandas DataFrame
- Data loading methods
- File I/O operations

## **Industry Application**
CSV files remain one of the most common data exchange formats in industry, making `read_csv()` an essential function for data scientists and ML engineers.