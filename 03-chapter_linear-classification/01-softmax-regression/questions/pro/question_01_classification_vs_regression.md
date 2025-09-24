# Question 1: Classification vs Regression Fundamentals

## Question Details
- **Question Number**: 1
- **Question Type**: Multiple Choice
- **Difficulty Level**: Easy
- **Learning Objective**: Students can distinguish between classification and regression problems and identify appropriate use cases for each.
- **Estimated Time**: 2 minutes
- **Related Concepts**: Problem formulation, supervised learning, output types

## Question Text

Which of the following scenarios is best suited for a **classification** problem rather than a regression problem?

A) Predicting the exact selling price of a house based on its features  
B) Estimating the number of days a patient will stay in the hospital  
C) Determining whether an email is spam or not spam  
D) Forecasting tomorrow's temperature in degrees Celsius  

## Answer Options
- A) Predicting house prices (continuous output)
- B) Estimating hospital stay duration (continuous output)
- C) Email spam detection (categorical output)
- D) Temperature forecasting (continuous output)

## Correct Answer
**C) Determining whether an email is spam or not spam**

## Detailed Explanation

### Correct Answer (C)
Email spam detection is a classic **classification** problem because:
- The output is **categorical**: either "spam" or "not spam"
- We're answering a **"which category?"** question
- The result is a discrete class label, not a continuous numerical value
- This represents a **hard assignment** to one of two mutually exclusive categories

### Why Other Options Are Incorrect

**A) House price prediction**: This is a **regression** problem because:
- Output is continuous (price can be any value within a range)
- We're answering "how much?" rather than "which category?"
- The target variable is numerical and has meaningful ordering

**B) Hospital stay duration**: This is a **regression** problem because:
- Output is continuous (days can include fractional values)
- We're predicting "how many?" days
- The target is a quantitative measurement

**D) Temperature forecasting**: This is a **regression** problem because:
- Temperature is a continuous variable
- We're predicting "how much?" (degrees)
- The output has infinite possible values within a range

### Key Distinction
- **Classification**: "Which category?" → Discrete, categorical outputs
- **Regression**: "How much?" or "How many?" → Continuous, numerical outputs

### Real-World Applications
Other classification examples from the material:
- Image classification (cat, dog, chicken)
- Customer signup prediction (will sign up / won't sign up)
- Medical diagnosis (disease A, B, or C)

**Reference**: Chapter introduction emphasizes this fundamental distinction between classification ("which category?") and regression ("how much?") problems.