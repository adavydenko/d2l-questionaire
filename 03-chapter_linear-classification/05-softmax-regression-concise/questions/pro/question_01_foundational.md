# Question 1: Foundational - Softmax Function Definition

## Question Details
- **Question Number**: 1
- **Type**: Multiple Choice
- **Difficulty Level**: Easy
- **Learning Objective**: Test basic understanding of the softmax function mathematical definition
- **Estimated Time**: 2 minutes
- **Related Concepts**: Softmax regression, probability distributions, normalization

## Question Text
Which of the following correctly represents the softmax function for computing the predicted probability ŷⱼ for class j?

A) ŷⱼ = oⱼ / Σₖ(oₖ)
B) ŷⱼ = exp(oⱼ) / Σₖ(exp(oₖ))
C) ŷⱼ = exp(oⱼ) / Σₖ(oₖ)
D) ŷⱼ = log(oⱼ) / Σₖ(log(oₖ))

## Correct Answer
**B) ŷⱼ = exp(oⱼ) / Σₖ(exp(oₖ))**

## Detailed Explanation

### Why B is Correct:
The softmax function applies the exponential function to each logit oⱼ and then normalizes by dividing by the sum of all exponentials. This ensures:
1. All outputs are positive (due to exponential function)
2. All outputs sum to 1 (due to normalization)
3. The function preserves the relative ordering of the logits while converting them to probabilities

### Why Other Options are Incorrect:
- **A)** Missing the exponential function - this would just be a linear normalization that doesn't guarantee positive values
- **C)** Incorrect denominator - should sum over exp(oₖ), not just oₖ
- **D)** Uses logarithm instead of exponential - this wouldn't create a proper probability distribution

### Reference to Material:
This definition comes directly from the mathematical formulation section of the tutorial, where the softmax function is presented as the standard way to convert logits into probabilities for multi-class classification.