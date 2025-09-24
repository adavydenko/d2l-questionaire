# Question 2: Missing Values Representation

**Question Type:** Fill-in-the-blank  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of how pandas represents missing values  
**Estimated Time:** 1.5 minutes  

## Question:
In pandas, missing values (such as empty cells or "NA" entries) are automatically represented as _______ when a dataset is loaded.

## Correct Answer:
NaN (not a number) / NaN

## Detailed Explanation:
When pandas reads a CSV file containing missing values (represented as "NA", empty cells, or other missing indicators), it automatically converts them to `NaN` (not a number). This provides a consistent way to represent missing data across different data types in pandas DataFrames.

**Key Points:**
- NaN is pandas' standard representation for missing data
- "NA" values in the original CSV become NaN in the DataFrame
- NaN values are of float type even in otherwise integer columns
- This standardization makes it easier to identify and handle missing data programmatically

**Reference to Material:** Section 2.2.2 shows how "NA" entries in the CSV file become "NaN" entries in the loaded DataFrame, as seen in the output where NumRooms and RoofType columns show NaN values.

## Related Concepts/Topics:
- Data quality issues
- Missing value identification
- Data preprocessing fundamentals
- NumPy NaN representation