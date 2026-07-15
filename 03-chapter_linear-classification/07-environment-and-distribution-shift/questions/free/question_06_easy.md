# Question 6: Concept Shift Example

**Type:** Multiple Choice  
**Difficulty:** Easy  
**Learning Objective:** Recognize examples of concept shift  
**Estimated Time:** 2 minutes

## Question

Which of the following is the best example of concept shift?

A) A sentiment classifier trained in 2005 on movie reviews, now applied to social media posts where slang terms like "sick" and "wicked" have shifted meaning from negative to positive  
B) Regional differences in soft drink naming ("soda" vs "pop")  
C) A face detector trained on photos tested on cartoons  
D) A medical model trained on young patients tested on elderly patients  

## Answer

**Correct Answer:** A) A sentiment classifier trained in 2005 on movie reviews, now applied to social media posts where slang terms like "sick" and "wicked" have shifted meaning from negative to positive

## Explanation

Concept shift occurs when the conditional distribution P(y|x) changes — that is, the relationship between features and labels shifts over time or context. In this example, the same textual features (words like "sick" or "wicked") that were reliably associated with negative sentiment in 2005 now signal positive sentiment in modern slang. The input distribution P(x) may be similar, but the mapping from features to labels has fundamentally changed, which is exactly what concept shift describes.

**Why other options represent different types of shift:**
- B) Regional soft drink naming ("soda" vs "pop") is a static linguistic convention, not a change in the feature-label relationship P(y|x); the same inputs map to the same beverage regardless of region.
- C) This is covariate shift — the input distribution P(x) changes (photos vs cartoons) while the underlying mapping from visual features to identity labels P(y|x) remains the same.
- D) This is covariate shift — the input distribution P(x) changes (age demographics shift the feature space) while the underlying disease-symptom relationships P(y|x) are assumed to hold across populations.

## Related Concepts
- Concept Shift (Label Shift)
- Nonstationary Distributions
- Temporal Changes in Feature-Label Relationships
- Covariate Shift