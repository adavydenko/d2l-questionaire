# Question 4: VC Dimension Basics

**Type:** True/False with Explanation  
**Difficulty:** Easy  
**Learning Objective:** Understand the basic concept of VC dimension  
**Estimated Time:** 2 minutes

## Question
**True or False:** The VC dimension of a model class is the largest number of data points for which the class can assign any arbitrary binary labeling.

## Correct Answer
True

## Explanation
**True:** The VC (Vapnik-Chervonenkis) dimension precisely measures the largest set of points that a function class can "shatter" - meaning it can assign any possible binary labeling to those points.

**Key aspects:**
- It's the maximum number of points, not just any number
- It requires the ability to achieve ALL possible 2^n labelings
- If a class can shatter n points but not n+1 points, its VC dimension is n

**Example:** Linear classifiers in d dimensions have VC dimension d+1 because:
- A line can assign any labeling to 3 points in 2D (VC = 3)
- But cannot assign all possible labelings to 4 points in 2D

VC dimension is crucial for understanding model complexity and generalization guarantees.

## Related Concepts
- Model complexity
- Shattering
- Statistical learning theory
- Generalization bounds