# Question 5: Hyperparameter Impact Analysis

## Question Details
- **Question Number:** 5
- **Type:** Scenario-based Multiple Choice
- **Difficulty Level:** Medium
- **Learning Objective:** Predict the impact of hyperparameter changes on model performance
- **Estimated Time:** 6 minutes
- **Related Concepts:** Hyperparameter tuning, model capacity, overfitting, computational efficiency

## Question Text

You are training the Fashion-MNIST MLP with the standard configuration (784 → 256 → 10, ReLU activation, learning rate=0.1). Your initial model achieves 85% accuracy after 10 epochs.

**Scenario:** Due to computational constraints, you need to reduce training time while maintaining reasonable performance. You are considering these modifications:

A) Reduce hidden layer size from 256 to 64 units
B) Increase learning rate from 0.1 to 0.5
C) Reduce batch size from 256 to 64
D) Remove the hidden layer entirely (revert to linear model)

Which modification is most likely to achieve your goal of faster training with acceptable performance loss?

## Answer Options
- A) Reduce hidden layer size from 256 to 64 units ✓
- B) Increase learning rate from 0.1 to 0.5
- C) Reduce batch size from 256 to 64
- D) Remove the hidden layer entirely (revert to linear model)

## Correct Answer
**A) Reduce hidden layer size from 256 to 64 units**

## Detailed Explanation

**Correct Answer (A): Reduce hidden layer size**
- **Speed improvement:** Reduces parameters from ~203K to ~51K (784×64 + 64×10 vs 784×256 + 256×10)
- **Performance impact:** Moderate reduction in model capacity, likely 5-10% accuracy drop
- **Computational benefit:** Faster forward/backward passes, less memory usage
- **Reasonable trade-off:** Maintains nonlinear capabilities while significantly reducing computation

**Why other options are problematic:**

**B) Increase learning rate to 0.5:**
- **Risk:** Very high learning rate may cause instability, overshooting optima
- **Unpredictable:** Could lead to worse performance or divergence
- **Speed:** May converge faster if stable, but risky

**C) Reduce batch size to 64:**
- **Speed impact:** Actually slows down training (more gradient updates per epoch)
- **Memory:** Reduces memory usage but increases total computation time
- **Performance:** May improve generalization but increases training time

**D) Remove hidden layer (linear model):**
- **Speed:** Fastest option, minimal parameters
- **Performance:** Severe accuracy drop (likely 15-20%), Fashion-MNIST benefits significantly from nonlinearity
- **Capability loss:** Linear models fundamentally limited for complex patterns

**Best practice:** Option A provides the best balance of speed improvement and maintained performance, following the principle of gradual capacity reduction rather than architectural elimination.
