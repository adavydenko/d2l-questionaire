# Question 6

**Type:** Scenario-based Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Apply understanding of numerical stability issues to practical scenarios

## Question Text

You are training a softmax regression model and notice that during training, some of your logits have values like [45.2, -67.8, 123.4, -23.1, 89.7]. What is the most likely consequence of using a naive softmax implementation (without LogSumExp trick) with these values?

A) The model will train normally but converge slowly  
B) You will encounter numerical overflow, resulting in NaN or infinity values  
C) The model will achieve better accuracy due to higher confidence predictions  
D) The gradients will become too small, causing vanishing gradient problems  

## Correct Answer
B) You will encounter numerical overflow, resulting in NaN or infinity values

## Detailed Explanation

**Correct Answer (B):** With logits like 123.4 and 89.7, computing exp(123.4) ≈ 10^53 and exp(89.7) ≈ 10^39 will cause numerical overflow since these values exceed the range of single precision floating point numbers (≈ 10^38). This leads to:
- Infinity values in the softmax computation
- NaN values when computing probabilities
- NaN gradients that prevent learning

**Analysis of the given logits:**
- Values like 123.4 and 89.7 are well outside the safe interval [-90, 90]
- exp(123.4) ≈ 2.3 × 10^53 (overflow)
- This would cause the entire softmax computation to fail

**Why other options are incorrect:**
- A) The model cannot train normally with NaN values
- C) High logit values don't improve accuracy if they cause numerical instability
- D) The primary issue is overflow, not vanishing gradients

**Reference to Material:** The chapter explains that values outside [-90, 90] lead to instability, and "we might find ourselves faced with a screenful of the dreaded NaN results."

## Estimated Time to Answer
3 minutes

## Related Concepts/Topics
- Numerical overflow and underflow
- Practical debugging in deep learning
- Logit value ranges
- Training stability issues