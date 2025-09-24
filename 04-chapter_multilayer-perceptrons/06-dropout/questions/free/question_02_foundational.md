# Question 2 - Foundational

## Question Details
- **Question Number:** 2
- **Question Type:** Fill in the blank
- **Difficulty Level:** Easy
- **Learning Objective:** Students can recall the mathematical formulation of dropout
- **Estimated Time:** 3 minutes
- **Related Topics:** Mathematical Formulation, Expected Value, Probability

## Question Text
Complete the mathematical formulation of dropout. With dropout probability p, each intermediate activation h is replaced by a random variable h' as follows:

h' = {
  _____ with probability p
  _____ otherwise
}

To maintain the expected value E[h'] = h, the scaling factor in the second case is ________.

## Answer
**Correct Answers:**
1. 0 (or zero)
2. h/(1-p)
3. 1/(1-p)

## Detailed Explanation

**Complete formulation:**
```
h' = {
  0 with probability p
  h/(1-p) otherwise
}
```

**Mathematical reasoning:**
The dropout mechanism works as follows:
1. With probability p, the neuron is "dropped out" (set to 0)
2. With probability (1-p), the neuron remains active but is scaled by 1/(1-p)

**Why scaling is necessary:**
The scaling factor 1/(1-p) ensures that the expected value is preserved:
- E[h'] = p × 0 + (1-p) × h/(1-p) = h
- This unbiased approach means that during training, the expected output of each layer remains the same as it would be without dropout

**Key insight:**
This scaling is crucial because it allows the network to use the same weights at test time (when dropout is disabled) without requiring different scaling factors.

**Related Concepts:**
- Unbiased estimation
- Expected value preservation
- Training vs. inference behavior
