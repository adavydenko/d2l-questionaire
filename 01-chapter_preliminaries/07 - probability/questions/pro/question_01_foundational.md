# Question 1: Probability vs Statistics Distinction

## Question Details
- **Question Number**: 1
- **Question Type**: Multiple Choice
- **Difficulty Level**: Easy
- **Learning Objective**: Distinguish between theoretical probability and empirical statistics
- **Estimated Time**: 2 minutes
- **Bloom's Taxonomy Level**: Remember/Understand

## Question Text

Which of the following best explains the fundamental difference between probability and statistics in the context of machine learning?

A) Probability deals with discrete events while statistics handles continuous distributions
B) Probability is computed from observed data while statistics are theoretical quantities
C) Probability represents theoretical quantities (0 to 1) inherent to data-generating processes, while statistics are empirical quantities computed from observed data
D) Probability is used for supervised learning while statistics are used for unsupervised learning

## Answer Options
- **A**: Incorrect - Both probability and statistics can handle discrete and continuous cases
- **B**: Incorrect - This reverses the actual relationship
- **C**: **CORRECT** - This accurately captures the theoretical vs empirical distinction
- **D**: Incorrect - Both are used across different types of learning

## Correct Answer
**C) Probability represents theoretical quantities (0 to 1) inherent to data-generating processes, while statistics are empirical quantities computed from observed data**

## Detailed Explanation

**Why C is correct:** This option accurately reflects the fundamental distinction presented in the D2L.ai chapter. Probabilities are theoretical quantities that exist independent of observation (e.g., the probability of getting heads on a fair coin is 0.5), while statistics are empirical quantities that we calculate from actual observed data (e.g., getting heads 52 times out of 100 tosses gives a statistic of 0.52).

**Why other options are incorrect:**
- **A**: Both probability and statistics can work with discrete and continuous distributions. This distinction is not fundamental to their difference.
- **B**: This completely reverses the relationship. Probabilities are theoretical, while statistics come from data.
- **D**: Both probability and statistics are fundamental to all types of machine learning, not specific to supervised or unsupervised learning.

**Connection to Deep Learning:** Understanding this distinction is crucial for interpreting model outputs (predictions are statistics computed from data) versus understanding the underlying data-generating process (which has inherent probabilities).

## Related Concepts/Topics
- Theoretical vs empirical quantities
- Data-generating processes
- Model prediction interpretation
- Law of Large Numbers
- Statistical inference

## Industry Relevance
This distinction helps ML practitioners understand when model predictions represent learned patterns from data (statistics) versus when they might reflect true underlying probabilities of events.