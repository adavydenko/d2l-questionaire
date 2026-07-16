# Question 7: Evaluating a Proposed ML Pipeline for IID Violations

**Question Type:** Design Critique  
**Difficulty Level:** Medium  
**Learning Objective:** Identify IID violations in a proposed data collection and deployment plan before they cause failures
**Estimated Time:** 6-7 minutes

## Question:
A team is planning the following pipeline to build a house-price prediction model:

- **Data collection:** Scrape 50,000 listings from a single real-estate website during one week in July 2025. Use listing price as the label.
- **Train/test split:** Sort listings by price, take the cheapest 80% as training data, and keep the most expensive 20% as the test set.
- **Deployment target:** Predict prices for listings posted on competing real-estate platforms across different cities, starting in January 2026.

Evaluate this pipeline from a generalization standpoint:

**Part 1:** List TWO specific ways the proposed setup may violate the IID assumption. For each violation, name whether it is a sampling bias, covariate shift, or concept drift.

**Part 2:** Predict the likely direction of the model's error on the test set compared to its true generalization error on the deployment target. Will the test-set error be an over-estimate or under-estimate of deployment error, and why?

**Part 3:** Propose ONE concrete change to the data collection or splitting strategy that would bring the evaluation closer to the IID ideal.

## Correct Answer:

### Part 1: IID Violations

**Violation 1 — Sampling bias (single source):**
All training data comes from one website during one week. The deployment target is multiple competing platforms in different cities. The feature distribution (listing style, price ranges, geographic coverage) on those platforms may differ systematically from the training source. This is a form of **covariate shift**: P(X) at training time differs from P(X) at deployment time.

**Violation 2 — Non-random train/test split:**
Sorting by price and using the cheapest 80% for training means the test set contains only high-price listings. The training and test splits are not drawn independently from the same distribution. This is a **sampling bias**: the test set is not a representative i.i.d. sample from the same distribution as the training set.

(Other acceptable answers: the one-week collection window may miss seasonal price variation — covariate shift; the six-month gap between data collection and deployment may involve price-level changes — concept drift.)

### Part 2: Direction of Error

The test-set error will likely be an **under-estimate** of the true deployment error.

Because the test set consists of the most expensive listings (a restricted, unrepresentative slice), the model may appear to generalize well within that narrow high-price regime while failing on the broader distribution of prices and geographies seen at deployment. Additionally, listings from a single source in July 2025 may not reflect price dynamics in January 2026 (seasonal effects, market changes), further inflating the gap between apparent test performance and actual deployment performance.

### Part 3: Corrective Change

**Collect data from multiple platforms and cities** and use a **random (or stratified-random) train/test split** rather than a price-sorted one. This ensures both splits are drawn i.i.d. from the same distribution. If temporal generalization is important, a time-based holdout (train on earlier months, test on a later month) would be more honest than a random split, but still beats the price-sorted approach.

## Related Concepts:
- IID assumption and its practical violations
- Covariate shift and concept drift
- Sampling bias in data collection
- Representative train/test splitting strategies