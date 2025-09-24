# Question 3: Linear Model Limitations

## Question Details
- **Question Number:** 3
- **Question Type:** True/False with Explanation
- **Difficulty Level:** Easy (Foundational)
- **Learning Objective:** Understand fundamental limitations of linear models
- **Estimated Time:** 4 minutes

## Question Text
**True or False:** Linear models assume a monotonic relationship between input features and output predictions.

**Explain your answer in 2-3 sentences.**

## Correct Answer
**True**

## Detailed Explanation

**True.** Linear models assume monotonic relationships, meaning that as an input feature increases, the output prediction must consistently either increase or decrease (based on the weight's sign). This assumption fails for many real-world scenarios where optimal values exist in the middle range, such as body temperature for health prediction or income levels for loan default risk.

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