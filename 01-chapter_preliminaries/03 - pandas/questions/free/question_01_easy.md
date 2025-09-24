# Question 1: Basic Data Loading Concept

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Test basic understanding of pandas CSV reading functionality  
**Estimated Time:** 2 minutes  

## Question:
Which pandas function is primarily used to read Comma-Separated Values (CSV) files into a DataFrame?

A) `pd.load_csv()`  
B) `pd.read_csv()`  
C) `pd.import_csv()`  
D) `pd.csv_read()`  

## Correct Answer:
B) `pd.read_csv()`

## Detailed Explanation:
**Correct Answer (B):** `pd.read_csv()` is the standard pandas function for reading CSV files. It automatically parses the CSV format and creates a DataFrame object with appropriate column names and data types.

**Why other options are incorrect:**
- A) `pd.load_csv()` - This function does not exist in pandas
- C) `pd.import_csv()` - This function does not exist in pandas  
- D) `pd.csv_read()` - This function does not exist in pandas

**Reference to Material:** Section 2.2.1 explicitly demonstrates using `pd.read_csv(data_file)` to load the house_tiny.csv dataset.

## Related Concepts/Topics:
- File I/O operations in pandas
- DataFrame creation
- Data loading for machine learning preprocessing
- CSV file format understanding