# Question 10: House Price Prediction Calculation

**Question Type**: Calculation Problem  
**Difficulty Level**: Medium  
**Learning Objective**: Apply linear regression model to make predictions with given parameters  
**Estimated Time**: 5 minutes  
**Related Concepts**: Linear Model Application, Vector Operations, Real-world Prediction

## Question:

A real estate company has trained a linear regression model to predict house prices based on area (in 1000 sq ft) and age (in years). The learned parameters are:

- Weight for area: w₁ = 50,000 (dollars per 1000 sq ft)
- Weight for age: w₂ = -2,000 (dollars per year) 
- Bias: b = 100,000 (dollars)

**Calculate the predicted price for a house with:**
- Area: 2,500 sq ft
- Age: 15 years

**Show your work using both the expanded form and vector notation.**

## Correct Answer:

**Step 1: Convert area to the model's units**
Area = 2,500 sq ft = 2.5 (in 1000 sq ft units)

**Step 2: Expanded form calculation**
price = w₁ × area + w₂ × age + b
price = 50,000 × 2.5 + (-2,000) × 15 + 100,000
price = 125,000 - 30,000 + 100,000
**price = $195,000**

**Step 3: Vector notation**
w = [50,000, -2,000]^T
x = [2.5, 15]^T
b = 100,000

ŷ = w^T × x + b
ŷ = [50,000, -2,000] • [2.5, 15] + 100,000
ŷ = 125,000 - 30,000 + 100,000 = **$195,000**

## Explanation:

**Key Steps**:
1. **Unit conversion**: Converting 2,500 sq ft to 2.5 (thousands of sq ft) to match the model's expected input format
2. **Weight interpretation**: 
   - Positive weight (50,000) for area means larger houses are more expensive
   - Negative weight (-2,000) for age means older houses are less expensive
3. **Bias interpretation**: The $100,000 bias represents the base price when area and age are zero

**Business Interpretation**:
- Each additional 1,000 sq ft increases price by $50,000
- Each additional year of age decreases price by $2,000
- A hypothetical new house (age 0) with no area would have base value $100,000

**Common Mistakes to Avoid**:
- Forgetting unit conversions (using 2,500 instead of 2.5)
- Sign errors with negative weights
- Omitting the bias term
- Misunderstanding vector dot product operations

**Sanity Check**: The prediction ($195,000) seems reasonable for a moderately-sized, 15-year-old house, validating our calculation.
