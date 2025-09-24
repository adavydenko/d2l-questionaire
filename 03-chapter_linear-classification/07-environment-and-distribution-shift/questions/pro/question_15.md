# Question 15 - Medium

## Question Type
Comparative Analysis

## Difficulty Level
Medium

## Learning Objective
Compare different approaches to handling distribution shift

## Question
Compare the advantages and disadvantages of (1) importance reweighting, (2) domain adaptation, and (3) complete model retraining for handling covariate shift. When would you use each approach?

## Answer Options
N/A

## Correct Answer
Importance reweighting: Advantages - fast, no architectural changes, theoretically grounded. Disadvantages - requires estimating density ratios, can be unstable with large weights. Use when: shift is moderate, target samples available. Domain adaptation: Advantages - learns transferable features, handles large shifts. Disadvantages - complex implementation, requires both domains. Use when: substantial shift, unlabeled target data available. Retraining: Advantages - optimal for target domain, straightforward. Disadvantages - expensive, requires labeled target data, loses source knowledge. Use when: fundamental shift, sufficient target data available.

## Detailed Explanation
Each approach has distinct trade-offs. Importance reweighting is mathematically elegant and fast but relies on accurate density ratio estimation and can become unstable with extreme weights. Domain adaptation learns domain-invariant representations but requires careful architectural design and both source and target data. Complete retraining gives optimal target performance but is resource-intensive and may lose valuable source domain knowledge. The choice depends on the magnitude of shift, available data, computational constraints, and business requirements. Often, hybrid approaches combining multiple methods work best.

## Estimated Time
10 minutes

## Related Concepts
Domain Adaptation, Transfer Learning, Resource Optimization

---
*Generated for Deep Learning Course - Environment and Distribution Shift*  
*Author: MiniMax Agent*  
*Date: 2025-09-19*
