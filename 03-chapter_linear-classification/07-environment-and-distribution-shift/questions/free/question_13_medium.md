# Question 13: Self-Driving Car Texture Problem

**Type:** Case Study Analysis  
**Difficulty:** Medium  
**Learning Objective:** Analyze failure modes in distribution shift  
**Estimated Time:** 5 minutes

## Question

A company training a roadside detector for self-driving cars used synthetic data from a game engine alongside real data. The model performed perfectly on test data from the game engine but failed catastrophically in real-world deployment. Investigation revealed that all roadside objects in the game had the same texture.

1. What fundamental problem does this illustrate?
2. How does this relate to the concept of spurious correlations?
3. What validation strategies could have caught this issue?
4. Propose two specific solutions to prevent this problem

## Answer

**Correct Answer:**

**1. Fundamental Problem:**
This illustrates **extreme covariate shift** combined with **spurious feature learning**. The model learned to detect a specific texture rather than actual roadside objects, making it completely fail when encountering real-world texture diversity.

**2. Spurious Correlations:**
- The uniform texture became a perfect predictor in training data
- Model exploited this "shortcut" instead of learning true object features
- 100% correlation between texture and "roadside" label in synthetic data
- Real world has no such correlation

**3. Validation Strategies:**
- **Domain-specific validation:** Test on real-world data early
- **Adversarial validation:** Train classifier to distinguish real vs synthetic
- **Feature visualization:** Analyze what features the model uses
- **Ablation studies:** Remove texture information and check performance
- **Cross-domain evaluation:** Never validate only on same domain as training

**4. Solutions:**
- **Data augmentation:** Add texture randomization to synthetic data
- **Domain randomization:** Vary all non-essential visual elements
- **Real data integration:** Ensure sufficient real-world examples
- **Feature constraints:** Design architectures that ignore texture

## Explanation

This case highlights how synthetic data can create deceptive correlations. The key lesson is that validation must include the target domain, and synthetic data should be carefully designed to avoid artificial shortcuts.

## Related Concepts
- Synthetic Data Generation
- Domain Randomization
- Spurious Correlations
- Adversarial Validation