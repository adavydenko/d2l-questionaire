# Question 4: Weight Decay Properties

## Question Details
- **Question Number:** 4
- **Question Type:** True/False with Explanation
- **Difficulty Level:** Easy
- **Learning Objective:** Test understanding of key properties and effects of weight decay
- **Estimated Time:** 4 minutes

## Question

**Evaluate each statement as True or False and provide a brief explanation:**

1. Weight decay pushes all model parameters (including bias terms) towards zero during training.
2. The name "weight decay" comes from the fact that weights are multiplied by a factor (1-ηλ) less than 1 at each training step.
3. Weight decay is equivalent to assuming a Gaussian prior on the weights in a Bayesian framework.
4. Larger values of λ always result in better model performance on the test set.

## Answer

**Correct Answers:**
1. **False**
2. **True**
3. **True**
4. **False**

## Detailed Explanation

1. **False - Weight decay pushes all model parameters (including bias terms) towards zero during training.**
   - Weight decay typically does NOT regularize bias terms
   - Most implementations apply weight decay only to weight parameters, not biases
   - This is because bias terms don't contribute to model complexity in the same way as weights
   - The extracted material specifically mentions: "Often, the bias term is not regularized"

2. **True - The name "weight decay" comes from the fact that weights are multiplied by a factor (1-ηλ) less than 1 at each training step.**
   - The SGD update rule with weight decay is: w ← (1-ηλ)w - (gradient term)
   - The factor (1-ηλ) is indeed less than 1 when λ > 0 and η > 0
   - This multiplicative factor causes weights to "decay" towards zero at each step
   - This is exactly why the technique is called "weight decay"

3. **True - Weight decay is equivalent to assuming a Gaussian prior on the weights in a Bayesian framework.**
   - In Bayesian terms, weight decay corresponds to placing a zero-mean Gaussian prior on the weights
   - The ℓ₂ penalty term corresponds to the negative log-likelihood of this Gaussian prior
   - This connection links regularization techniques to Bayesian inference principles
   - The exercises section mentions this Bayesian interpretation: P(w|x) ∝ P(x|w)P(w)

4. **False - Larger values of λ always result in better model performance on the test set.**
   - There's an optimal value of λ that balances bias and variance
   - Too small λ: underfitting (high bias)
   - Too large λ: overfitting prevention but potential underfitting
   - The optimal λ should be found using validation set or cross-validation
   - The material emphasizes that λ "must be tuned to find the optimal balance"

## Related Concepts/Topics
- SGD update rules
- Bayesian inference in machine learning
- Bias-variance trade-off
- Hyperparameter optimization
- Regularization strength tuning

## Reference
Based on content from "Dive into Deep Learning" Chapter 3.7: Weight Decay