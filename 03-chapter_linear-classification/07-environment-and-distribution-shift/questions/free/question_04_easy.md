# Question 4: Covariate Shift Definition

**Type:** Multiple Choice  
**Difficulty:** Easy  
**Learning Objective:** Identify characteristics of covariate shift  
**Estimated Time:** 2 minutes

## Question

In covariate shift, which of the following remains unchanged?

A) The input distribution P(x)  
B) The conditional distribution P(y|x)  
C) The joint distribution P(x,y)  
D) The label distribution P(y)  

## Answer

**Correct Answer:** B) The conditional distribution P(y|x)

## Explanation

Covariate shift occurs when:
- The input distribution P(x) **changes** between training and test time
- The conditional distribution P(y|x) **remains the same**
- This means the labeling function doesn't change, only the distribution of inputs

This assumption makes sense when we believe that x causes y. For example, in image classification, the relationship between image features and categories stays the same, but we might encounter different types of images (different lighting, angles, etc.).

**Why other options are incorrect:**
- A) P(x) changes in covariate shift
- C) P(x,y) = P(y|x)P(x) changes because P(x) changes
- D) P(y) may change as a consequence of P(x) changing

## Related Concepts
- Importance Weighting
- Domain Adaptation
- Causality
- Feature Distribution