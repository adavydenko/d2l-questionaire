# Question 5: Information Theory Fundamentals

## Question Details
- **Question Number**: 5
- **Question Type**: Fill-in-the-blank
- **Difficulty Level**: Easy
- **Learning Objective**: Students understand basic information theory concepts of entropy and surprisal and their relationship to probability.
- **Estimated Time**: 4 minutes
- **Related Concepts**: Information theory, entropy, surprisal, probability distributions, cross-entropy

## Question Text

Complete the following statements about information theory concepts:

1. **Surprisal** of an event with probability P(j) is calculated as: **Surprisal(j) = ___________**

2. An event with **lower probability** has __________ surprisal than an event with higher probability.

3. **Entropy** H[P] quantifies the __________ amount of information contained in a probability distribution P.

4. If a fair coin (P(heads) = P(tails) = 0.5) is flipped, the surprisal of getting heads is **_________** bits.

## Correct Answers

1. **Surprisal(j) = -log P(j)** or **Surprisal(j) = log(1/P(j))**

2. An event with **lower probability** has **higher** surprisal than an event with higher probability.

3. **Entropy** H[P] quantifies the **expected** amount of information contained in a probability distribution P.

4. If a fair coin (P(heads) = P(tails) = 0.5) is flipped, the surprisal of getting heads is **1** bit.

## Detailed Explanation

### Question 1: Surprisal Formula

**Correct answers**: 
- **Surprisal(j) = -log P(j)**
- **Surprisal(j) = log(1/P(j))**

Both forms are mathematically equivalent:
- **-log P(j) = log(1/P(j))** by logarithm properties
- The **negative sign** ensures surprisal is positive (since 0 ≤ P(j) ≤ 1)

**Intuition**:
- **Rare events** (small P(j)) → **high surprisal** (large -log P(j))
- **Common events** (large P(j)) → **low surprisal** (small -log P(j))
- **Certain events** (P(j) = 1) → **zero surprisal** (-log 1 = 0)

### Question 2: Probability-Surprisal Relationship

**Correct answer**: **higher**

This follows from the **monotonically decreasing** nature of the logarithm:

**Mathematical proof**:
- If P₁ < P₂, then 1/P₁ > 1/P₂
- Therefore: log(1/P₁) > log(1/P₂)
- So: Surprisal(1) > Surprisal(2)

**Examples**:
- **Lottery win** (P = 10⁻⁸) → Surprisal = 8 log(10) ≈ 26.6 bits
- **Coin flip** (P = 0.5) → Surprisal = 1 bit
- **Sunrise** (P ≈ 0.9999) → Surprisal ≈ 0.0001 bits

### Question 3: Entropy Definition

**Correct answer**: **expected**

Entropy is the **expected value** of surprisal:

**H[P] = Σⱼ -P(j) log P(j) = Eₚ₋ₛ[-log P(j)]**

**Components**:
- **P(j)**: Probability weight for each outcome
- **-log P(j)**: Surprisal of each outcome  
- **Sum**: Weighted average (expectation) of all surprisals

**Interpretation**:
- **High entropy**: Distribution is spread out, high uncertainty
- **Low entropy**: Distribution is concentrated, low uncertainty
- **Maximum entropy**: Uniform distribution
- **Minimum entropy**: Deterministic (all probability on one outcome)

### Question 4: Fair Coin Calculation

**Correct answer**: **1** bit

**Calculation**:
- P(heads) = 0.5
- Surprisal = -log₂(0.5) = -log₂(1/2) = -(-1) = 1 bit

**Alternative calculation**:
- Surprisal = log₂(1/P) = log₂(1/0.5) = log₂(2) = 1 bit

**Why "bits"?**
- Using **base-2 logarithm** gives results in bits
- **1 bit** = minimum information needed to distinguish between 2 equally likely outcomes
- Fair coin flip is the **canonical example** of 1 bit of information

### Connection to Cross-Entropy Loss

These concepts directly relate to classification:

1. **Surprisal in classification**: -log(ŷᵢ) where i is the true class
2. **Cross-entropy loss**: Expected surprisal under the true distribution
3. **Model confidence**: Lower surprisal = higher confidence = better prediction

### Information Theory Applications

**Data compression**:
- **Entropy** provides the theoretical limit for lossless compression
- **Frequent symbols** get short codes (low surprisal)
- **Rare symbols** get long codes (high surprisal)

**Machine learning**:
- **Cross-entropy** measures information gained by using model predictions
- **KL divergence** quantifies difference between distributions
- **Mutual information** measures dependency between variables

### Base of Logarithm

- **Base 2**: Results in **bits** (common in computer science)
- **Base e**: Results in **nats** (natural units, common in mathematics)
- **Base 10**: Results in **dits** (less common)

**Conversion**: To convert between bases, multiply by appropriate constant

### Historical Context

From the chapter references:
- **Shannon (1948)**: Founded information theory
- **Concepts** originated from telecommunications and data transmission
- **Applications** now span machine learning, physics, biology, and economics

**Reference**: Chapter section "Information Theory Basics" introduces these fundamental concepts with mathematical precision and intuitive explanations.