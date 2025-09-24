# Question 8: Marginalization and Joint Probabilities

**Difficulty Level:** Medium  
**Question Type:** Problem-solving with Tables  
**Learning Objective:** Apply marginalization to extract information from joint distributions  
**Estimated Time:** 6 minutes  

## Question

A deep learning model's training process involves two binary random variables:
- **C**: Model converges (C=1) or doesn't converge (C=0)
- **L**: Learning rate is optimal (L=1) or suboptimal (L=0)

The joint probability table is:

|      | L=0  | L=1  |
|------|------|------|
| C=0  | 0.35 | 0.05 |
| C=1  | 0.15 | 0.45 |

**Calculate:**
1. P(C=1) - probability of convergence
2. P(L=1) - probability of optimal learning rate  
3. P(C=1|L=1) - probability of convergence given optimal learning rate
4. P(L=1|C=1) - probability of optimal learning rate given convergence
5. Are C and L independent? Show your work.

## Correct Answer

### 1. P(C=1) = 0.60
**Calculation:** P(C=1) = P(C=1,L=0) + P(C=1,L=1) = 0.15 + 0.45 = 0.60

### 2. P(L=1) = 0.50  
**Calculation:** P(L=1) = P(C=0,L=1) + P(C=1,L=1) = 0.05 + 0.45 = 0.50

### 3. P(C=1|L=1) = 0.90
**Calculation:** P(C=1|L=1) = P(C=1,L=1) / P(L=1) = 0.45 / 0.50 = 0.90

### 4. P(L=1|C=1) = 0.75
**Calculation:** P(L=1|C=1) = P(C=1,L=1) / P(C=1) = 0.45 / 0.60 = 0.75

### 5. C and L are NOT independent

## Independence Test

For independence, we need: P(C,L) = P(C)P(L) for all values.

**Test P(C=1,L=1):**
- Observed: P(C=1,L=1) = 0.45
- If independent: P(C=1)P(L=1) = 0.60 × 0.50 = 0.30
- Since 0.45 ≠ 0.30, **C and L are dependent**

**Alternative test using conditional probability:**
- If independent: P(C=1|L=1) should equal P(C=1)
- We found: P(C=1|L=1) = 0.90 and P(C=1) = 0.60
- Since 0.90 ≠ 0.60, **C and L are dependent**

## Interpretation

The results show that:
- The model converges 60% of the time overall
- Optimal learning rates occur 50% of the time
- With an optimal learning rate, convergence probability increases to 90%
- When the model converges, there's a 75% chance the learning rate was optimal
- **Strong positive dependence**: Optimal learning rates significantly improve convergence

## Related Concepts
- Marginalization (summing over joint distributions)
- Conditional probability calculations
- Independence testing
- Joint vs. marginal distributions
- Hyperparameter optimization insights

## Practical Applications
This type of analysis helps in:
- Understanding hyperparameter effects
- Optimizing training procedures  
- Debugging model training issues
- Making informed decisions about learning rate schedules