# Question 5 - Easy

## Question Type
Multiple Choice

## Difficulty Level
Easy

## Learning Objective
Recognize real-world examples of distribution shift

## Question
Which of the following four scenarios best represents **concept shift** (also called concept drift)? Concept shift is defined here as a change in the conditional distribution P(y | x) — i.e., the mapping from inputs to labels changes — while covariate shift is a change only in the marginal input distribution P(x) with P(y | x) remaining stable. Select the single best answer from the options below.

## Answer Options
A. Training a model on summer weather data and testing on winter data
B. Training on high-resolution images and testing on low-resolution images
C. Training a spam filter that becomes ineffective as spammers change their tactics
D. Training on data from one geographic region and testing on another

## Correct Answer
C

## Detailed Explanation
Concept shift occurs when the underlying relationship between inputs and outputs — P(y | x) — changes over time. Option C is the best example: spammers actively adapt their tactics, so the same email features that once reliably indicated spam no longer do. The conditional mapping from features to labels shifts, not merely the feature distribution itself.

Options A, B, and D represent covariate shift: the input distribution P(x) changes (seasonal weather patterns, image resolution, geographic feature distributions), but the underlying labeling rule P(y | x) — "does this pattern correspond to the target class?" — remains stable across domains. No change in the feature-to-label mapping is implied by any of those three scenarios.

## Estimated Time
3 minutes

## Related Concepts
Adversarial Examples, Temporal Shift, Adaptive Systems

---
*Generated for Deep Learning Course - Environment and Distribution Shift*  
*Date: 2025-09-19*
