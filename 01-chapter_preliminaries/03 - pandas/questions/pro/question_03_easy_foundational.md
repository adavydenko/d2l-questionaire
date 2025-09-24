# Question 3 - Foundational (Easy)

## **Question Details**
- **Question Number:** 3
- **Question Type:** True/False
- **Difficulty Level:** Easy
- **Learning Objective:** Understand automatic NaN conversion in pandas
- **Estimated Time:** 1.5 minutes

## **Question Text**
**True or False:** When using `pandas.read_csv()`, string values "NA" in the CSV file are automatically converted to NaN (Not a Number) values.

## **Answer**
**Correct Answer:** True

## **Detailed Explanation**
**True:** This statement is correct. The tutorial explicitly demonstrates this behavior. When pandas reads the CSV file containing "NA" strings, it automatically converts them to NaN values. This is shown in the example where the original CSV contains:

```
NumRooms,RoofType,Price
NA,NA,127500
```

But after reading with `pd.read_csv()`, the output shows:
```
   NumRooms RoofType   Price
0       NaN      NaN  127500
```

This automatic conversion is a helpful feature of pandas that recognizes common missing value representations and standardizes them to NaN, which is Python/pandas' standard way of representing missing numerical data.

## **Related Concepts/Topics**
- Missing value representations
- NaN (Not a Number)
- Data type conversion
- pandas default behaviors
- CSV parsing

## **Industry Application**
This automatic conversion is crucial in real-world datasets where missing values might be represented as "NA", "NULL", "N/A", or other string values.