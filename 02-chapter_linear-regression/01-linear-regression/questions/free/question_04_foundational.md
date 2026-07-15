# Question 4: Foundational - Linear Regression Assumptions

**Difficulty Level:** Easy  
**Question Type:** Multiple Choice (Select All That Apply)  
**Learning Objective:** Test understanding of core assumptions in linear regression  
**Estimated Time:** 3 minutes

## Question

Which of the following are key assumptions underlying linear regression? (Select all that apply)

A) The relationship between features and target is approximately linear  
B) All features must be continuous variables  
C) Observation noise follows a Gaussian distribution  
D) The number of features must exceed the number of examples

## Correct Answer
A and C

## Explanation

**Correct Answers:**
- **A) The relationship between features and target is approximately linear:** This is fundamental to linear regression - we assume the conditional mean E[Y|X=x] is a weighted sum of features
- **C) Observation noise follows a Gaussian distribution:** This assumption connects linear regression to maximum likelihood estimation and justifies using mean squared error as the loss function

**Incorrect Options:**
- **B) All features must be continuous variables:** Linear regression can work with both continuous and categorical features (when properly encoded)
- **D) The number of features must exceed the number of examples:** This describes an "over-parameterized" scenario that's not required for linear regression and can actually cause problems

## Related Concepts
- Statistical assumptions in machine learning
- Maximum likelihood estimation
- Linear model limitations

## Reference
D2L Chapter: Linear Regression - Model assumptions