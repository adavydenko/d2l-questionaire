# Question 11: Label Shift vs Covariate Shift

**Type:** Comparative Analysis  
**Difficulty:** Medium  
**Learning Objective:** Compare and contrast different types of distribution shift  
**Estimated Time:** 5 minutes

## Question

Consider two scenarios:

**Scenario A:** A face recognition system trained on daytime photos with even lighting is deployed for nighttime security footage with infrared lighting.

**Scenario B:** A sentiment analysis model trained on movie reviews (50% positive, 50% negative) is deployed on social media posts (80% positive, 20% negative).

For each scenario:
1. Identify the type of distribution shift
2. Explain which distributions change and which remain constant
3. Suggest an appropriate correction approach

## Answer

**Correct Answer:**

**Scenario A: Covariate Shift**
1. *Type:* Covariate Shift
2. *Changes:*
   - P(x) changes: Different lighting conditions, image quality
   - P(y|x) stays same: Same people have same identities regardless of lighting
3. *Correction:* Importance weighting using domain classifier to distinguish daytime vs nighttime images

**Scenario B: Label Shift**
1. *Type:* Label Shift
2. *Changes:*
   - P(y) changes: Different sentiment distribution (50/50 → 80/20)
   - P(x|y) stays same: Positive posts still use positive language patterns
3. *Correction:* 
   - Estimate target P(y) using confusion matrix method
   - Reweight training examples by P_target(y)/P_source(y) ratios

## Explanation

The key distinction:
- **Covariate shift:** Input appearance changes, but relationship stays same
- **Label shift:** Input-given-label stays same, but label frequency changes

Choosing the right correction method depends on correctly identifying which assumptions hold in your specific problem.

## Related Concepts
- Domain Adaptation
- Assumption Validation
- Causality Direction
- Correction Strategy Selection