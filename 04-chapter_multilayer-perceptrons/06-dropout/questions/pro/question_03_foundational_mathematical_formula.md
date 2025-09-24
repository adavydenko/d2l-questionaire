# Question 3: Dropout Mathematical Formulation

## Question Details
- **Question Number**: 3
- **Question Type**: Fill-in-the-blank
- **Difficulty Level**: Easy
- **Category**: Foundational (30%)
- **Estimated Time**: 3-4 minutes

## Learning Objective
Test recall of the mathematical formulation of dropout and understanding of the rescaling mechanism.

## Question
Complete the mathematical formulation of dropout:

Given a neuron's activation `h` and dropout probability `p`, the dropout operation produces `h'` according to:

h' = {
  _______ with probability p
  _______ otherwise
}

To maintain the expected value, we ensure that E[h'] = _______.

## Correct Answer
h' = {
  **0** with probability p
  **h / (1-p)** otherwise
}

To maintain the expected value, we ensure that E[h'] = **h**.

## Answer Explanation

### Mathematical Breakdown:

1. **Zero with probability p**: When dropout occurs (probability p), the neuron's output is set to 0

2. **h / (1-p) otherwise**: When the neuron is kept (probability 1-p), its value is rescaled by dividing by (1-p)

3. **Expectation invariance**: E[h'] = h ensures that the expected output remains the same

### Why Rescaling is Necessary:
The rescaling factor `1/(1-p)` is crucial because it compensates for the neurons that are dropped. Without this rescaling:
- If we just used `h` for kept neurons, the expected output would be `(1-p) × h`
- The rescaling ensures: `E[h'] = p × 0 + (1-p) × h/(1-p) = h`

### Practical Example:
- If p = 0.5 (50% dropout), kept neurons are multiplied by 1/(1-0.5) = 2
- This compensates for the fact that only half the neurons are active

## Related Concepts
- Expected value and probability
- Bias correction in sampling
- Stochastic regularization
- Mathematical foundations of dropout

## Reference from Material
Direct formula from chapter: "h′ = { 0 with probability p; h / (1-p) otherwise }" and "E[h′] = h"