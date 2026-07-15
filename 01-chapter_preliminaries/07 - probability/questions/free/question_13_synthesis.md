# Question 13: Designing a Probabilistic Spam Filter

**Difficulty Level:** Hard  
**Question Type:** Complex Design Problem  
**Learning Objective:** Integrate multiple probability concepts to design a real-world system  
**Estimated Time:** 20 minutes  

## Question

You are designing a simple email spam filter using probability theory. The filter observes two binary features of each email and then decides whether it is spam.

**Setup:**
- Let S = 1 denote "spam" and S = 0 denote "not spam". From historical data, P(S = 1) = 0.3.
- Feature A = 1 if the email contains the word "prize"; P(A = 1 | S = 1) = 0.8, P(A = 1 | S = 0) = 0.1.
- Feature B = 1 if the sender is unknown; P(B = 1 | S = 1) = 0.7, P(B = 1 | S = 0) = 0.2.
- Assume A and B are **conditionally independent** given S.

**Your Tasks:**

### Part A: Bayesian Inference (8 points)
1. Write the formula for P(S = 1 | A = 1, B = 1) using Bayes' theorem and the conditional independence assumption.
2. Compute P(S = 1 | A = 1, B = 1) numerically. Show all intermediate steps.
3. Compute P(S = 1 | A = 1, B = 0) and compare it to the result from (2). Explain the difference intuitively.

### Part B: Conditional Independence (7 points)
1. Explain in one or two sentences what "A and B are conditionally independent given S" means in this context. Would you expect this assumption to hold exactly in practice? Why or why not?
2. Without the conditional independence assumption, what additional probabilities would you need to compute P(S = 1 | A = 1, B = 1)?
3. Suppose you now learn that features A and B are in fact positively correlated even among spam emails (e.g., emails with "prize" tend also to have unknown senders at a rate higher than 0.7 × 0.8). How would ignoring this correlation affect your estimate of P(S = 1 | A = 1, B = 1) — would it be over- or under-estimated? Justify your answer.

### Part C: Decision Making Under Uncertainty (5 points)
1. You must choose one of two actions: **flag as spam** or **deliver to inbox**. Suppose the cost of a false positive (flagging legitimate email as spam) is 5 units and the cost of a false negative (delivering spam) is 1 unit. Using expected cost, derive the threshold on P(S = 1 | features) above which you should flag the email as spam.
2. Using the threshold from (1), would you flag an email with A = 1, B = 1? What about A = 1, B = 0?
3. How would your threshold change if the cost of a false positive doubled to 10 units? Explain the direction of change and why it makes intuitive sense.

## Model Answer

### Part A: Bayesian Inference

#### 1. Formula

By Bayes' theorem and conditional independence of A and B given S:

```
P(S=1 | A=1, B=1) = P(A=1 | S=1) × P(B=1 | S=1) × P(S=1)
                    ─────────────────────────────────────────
                                   P(A=1, B=1)
```

where the denominator is obtained by marginalizing over S:

```
P(A=1, B=1) = P(A=1|S=1)P(B=1|S=1)P(S=1) + P(A=1|S=0)P(B=1|S=0)P(S=0)
```

#### 2. Numerical Computation for A=1, B=1

Numerator (spam):
```
P(A=1|S=1) × P(B=1|S=1) × P(S=1) = 0.8 × 0.7 × 0.3 = 0.168
```

Denominator term for non-spam:
```
P(A=1|S=0) × P(B=1|S=0) × P(S=0) = 0.1 × 0.2 × 0.7 = 0.014
```

Denominator:
```
P(A=1, B=1) = 0.168 + 0.014 = 0.182
```

Posterior:
```
P(S=1 | A=1, B=1) = 0.168 / 0.182 ≈ 0.923
```

#### 3. Computation for A=1, B=0 and Comparison

Numerator (spam):
```
P(A=1|S=1) × P(B=0|S=1) × P(S=1) = 0.8 × 0.3 × 0.3 = 0.072
```

Denominator term for non-spam:
```
P(A=1|S=0) × P(B=0|S=0) × P(S=0) = 0.1 × 0.8 × 0.7 = 0.056
```

Denominator:
```
P(A=1, B=0) = 0.072 + 0.056 = 0.128
```

Posterior:
```
P(S=1 | A=1, B=0) = 0.072 / 0.128 = 0.5625
```

**Comparison:** Observing B = 1 (unknown sender) as well as A = 1 raises the posterior from 0.5625 to 0.923. This makes intuitive sense: an unknown sender is more common among spam, so it provides strong additional evidence of spam on top of the "prize" keyword.

### Part B: Conditional Independence

#### 1. Meaning and Practicality

"A and B are conditionally independent given S" means that, once we know whether an email is spam, learning whether it contains "prize" tells us nothing extra about whether the sender is unknown, and vice versa. In practice this assumption is unlikely to hold exactly: spam campaigns often use a bundle of tactics together (certain keywords plus disguised senders), creating correlation between A and B even within the spam class.

#### 2. Additional Probabilities Needed Without Independence

Without the conditional independence assumption we would need the joint conditional probabilities directly:
- P(A = 1, B = 1 | S = 1)
- P(A = 1, B = 1 | S = 0)

(and corresponding values for all four combinations of A and B) rather than the individual conditionals P(A | S) and P(B | S).

#### 3. Effect of Ignoring Positive Correlation

If A and B are positively correlated within spam (i.e., P(A=1, B=1 | S=1) > P(A=1|S=1) × P(B=1|S=1) = 0.56), then the true numerator is larger than 0.168. The independence assumption under-counts the evidence from spam, so the estimated P(S=1 | A=1, B=1) ≈ 0.923 is an **underestimate** of the true posterior.

### Part C: Decision Making Under Uncertainty

#### 1. Optimal Threshold

Let p = P(S = 1 | features). Flag as spam if the expected cost of flagging is less than the expected cost of delivering:

```
Cost(flag)    = 0 × p + 5 × (1 − p)   =  5(1 − p)
Cost(deliver) = 1 × p + 0 × (1 − p)   =  p
```

Flag when Cost(flag) < Cost(deliver):
```
5(1 − p) < p
5 − 5p   < p
5        < 6p
p        > 5/6 ≈ 0.833
```

**Threshold: flag if P(S=1 | features) > 5/6 ≈ 0.833.**

#### 2. Decisions for the Two Emails

- A=1, B=1: P(S=1) ≈ 0.923 > 0.833 → **flag as spam**.
- A=1, B=0: P(S=1) = 0.5625 < 0.833 → **deliver to inbox**.

#### 3. Effect of Doubling the False-Positive Cost to 10

New threshold:
```
10(1 − p) < p  →  10 < 11p  →  p > 10/11 ≈ 0.909
```

The threshold **increases** from 0.833 to 0.909. This makes intuitive sense: when flagging legitimate email is more costly, we require stronger evidence of spam before flagging, so we become more conservative (fewer emails are flagged).

## Related Concepts
- Bayes' theorem and posterior inference
- Conditional independence and the naive Bayes model
- Marginalization and the law of total probability
- Expected value and decision theory
- Prior and posterior probabilities

## Assessment Criteria
- Correct application of Bayes' theorem (30%)
- Accurate numerical computations (30%)
- Understanding of conditional independence (20%)
- Expected-cost reasoning and threshold derivation (20%)