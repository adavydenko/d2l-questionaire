# Question 3: Linear Model Limitations

## Question Details
- **Question Number:** 3
- **Question Type:** True/False with Explanation
- **Difficulty Level:** Easy (Foundational)
- **Learning Objective:** Understand fundamental limitations of linear models
- **Estimated Time:** 4 minutes

## Question Text
**True or False:** In a linear model, the relationship between any single input feature and the output prediction is monotonic — that is, holding all other features fixed, increasing that feature will always cause the output to either consistently increase or consistently decrease (never reverse direction).

**Explain your answer in 2-3 sentences.**

## Correct Answer
**True**

## Detailed Explanation

**True.** In a linear model each feature has a fixed weight, so holding all other features constant, increasing one feature causes the output to move in exactly one direction (up if the weight is positive, down if negative) without ever reversing — this is the per-feature monotonicity constraint. This assumption fails for many real-world scenarios where a single feature has an optimal value in the middle of its range, such as body temperature for health prediction or income levels for loan default risk.

**Why this is a limitation:**
- **U-shaped relationships:** Cannot model scenarios where both very low and very high values of a feature lead to poor outcomes
- **Context dependency:** Cannot capture situations where a feature's importance depends on other features
- **Non-linear patterns:** Cannot represent complex interactions between features

**Examples where monotonicity fails:**
1. **Loan default prediction:** Both very low income (financial stress) and very high income (overconfidence) might increase default risk
2. **Health from body temperature:** Both hypothermia and fever indicate poor health
3. **Image classification:** Pixel significance depends on context and neighboring pixels

## Related Concepts
- Linear model assumptions
- Monotonic relationships
- Non-linear patterns
- Feature interactions
- Need for hidden layers

## References
Section 5.1.1.1: Limitations of Linear Models