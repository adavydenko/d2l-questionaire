# Question 7: Application - Real-World Problem Formulation

**Difficulty Level:** Medium  
**Question Type:** Short Answer  
**Learning Objective:** Test ability to formulate real-world problems as linear regression  
**Estimated Time:** 6 minutes

## Question

A retail company wants to predict daily sales revenue based on the following factors:
- Number of customers who visited the store
- Average temperature that day
- Whether it's a weekend (1) or weekday (0)
- Amount spent on advertising that day

1. Formulate this as a linear regression problem by defining:
   - Features (X)
   - Target variable (y)
   - Expected form of the prediction equation

2. If you collected data for 100 days, what would be the dimensions of your design matrix X?

## Correct Answer

**1. Problem Formulation:**

**Features (X):**
- x₁: Number of customers who visited the store
- x₂: Average temperature that day
- x₃: Weekend indicator (1 for weekend, 0 for weekday)
- x₄: Amount spent on advertising that day

**Target variable (y):**
- Daily sales revenue (in dollars or appropriate currency)

**Prediction equation:**
- ŷ = w₁x₁ + w₂x₂ + w₃x₃ + w₄x₄ + b
- Where:
  - ŷ = predicted daily sales revenue
  - w₁, w₂, w₃, w₄ = learned weights for each feature
  - b = bias term (base revenue level)

**2. Design Matrix Dimensions:**
- X would be 100 × 4 (100 days × 4 features)
- Each row represents one day's data
- Each column represents one feature across all days

## Related Concepts
- Feature engineering
- Categorical variable encoding
- Business problem modeling
- Dataset organization

## Reference
D2L Chapter: Linear Regression - Problem formulation and design matrix