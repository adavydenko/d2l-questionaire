# Question 13: Comparing MLPs to Other Methods

**Question Type:** Comparative Analysis  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to compare MLPs with alternative approaches mentioned in the material

## Question

The material mentions several approaches for handling nonlinear relationships: kernel methods, decision trees, and MLPs. Consider a dataset with 10,000 samples and 50 features for a binary classification task.

**Part A:** Compare the computational complexity of training for each approach.

**Part B:** Analyze the advantages and disadvantages of each method.

**Part C:** Given the following scenarios, which method would you recommend?

1. **Scenario 1:** Small dataset (500 samples), high-dimensional features (1000 features), need exact solution
2. **Scenario 2:** Large dataset (1M samples), moderate features (100), need fast inference
3. **Scenario 3:** Medium dataset (50K samples), complex patterns, need interpretability

## Expected Answer

**Part A - Computational Complexity Analysis:**

**Kernel Methods (SVM with RBF kernel):**
- **Training:** O(n²) to O(n³) where n = number of samples
- **For 10K samples:** Very computationally expensive
- **Memory:** Must store kernel matrix (potentially 10K × 10K)
- **Inference:** O(k × d) where k = number of support vectors, d = features

**Decision Trees:**
- **Training:** O(n × d × log n) for balanced tree
- **For 10K samples:** Quite manageable
- **Memory:** Tree structure (relatively small)
- **Inference:** O(log n) - very fast

**MLPs:**
- **Training:** O(n × parameters × epochs)
- **Example:** 50→100→100→1 = 15,201 parameters
- **For 10K samples:** Moderate computational cost
- **Memory:** Store parameters and activations
- **Inference:** O(parameters) - very fast

**Part B - Advantages and Disadvantages:**

**Kernel Methods:**

*Advantages:*
- Exact solution in infinite-dimensional space
- Strong theoretical guarantees
- No local minima issues
- Excellent for small to medium datasets
- Can handle complex decision boundaries

*Disadvantages:*
- Poor scalability (O(n²) or worse)
- Memory intensive for large datasets
- Slower inference (depends on support vectors)
- Hyperparameter tuning can be challenging

**Decision Trees:**

*Advantages:*
- Highly interpretable
- Fast training and inference
- No need for feature scaling
- Handles mixed data types naturally
- Can capture feature interactions

*Disadvantages:*
- Prone to overfitting
- Instability (small data changes → different trees)
- Difficulty with smooth decision boundaries
- Bias toward features with more levels
- Limited expressivity for complex patterns

**MLPs:**

*Advantages:*
- Universal approximation capability
- Scalable to large datasets
- Fast inference once trained
- Flexible architecture design
- Can learn hierarchical representations

*Disadvantages:*
- No theoretical guarantees (local minima)
- Requires careful hyperparameter tuning
- Black box (limited interpretability)
- Needs feature scaling/normalization
- Can overfit without regularization

**Part C - Method Recommendations:**

**Scenario 1: Small dataset (500), high-dimensional (1000), need exact solution**

**Recommendation: Kernel Methods (SVM)**

*Reasoning:*
- Small dataset size makes O(n²) complexity manageable
- High dimensionality favors kernel methods (curse of dimensionality)
- "Exact solution" requirement points to kernel methods' theoretical guarantees
- MLPs would likely overfit with 500 samples and 1000 features
- Decision trees would struggle with high dimensionality

*Implementation:*
- Use RBF or polynomial kernel
- Apply regularization (C parameter tuning)
- Consider feature selection if computational budget is tight

**Scenario 2: Large dataset (1M), moderate features (100), need fast inference**

**Recommendation: MLPs**

*Reasoning:*
- Large dataset suits MLP's scalability
- Fast inference requirement (MLPs excel once trained)
- Kernel methods would be prohibitively expensive (1M² kernel matrix)
- Decision trees could work but MLPs likely better accuracy for complex patterns

*Implementation:*
- Use mini-batch SGD for training
- Moderate network size (e.g., 100→200→100→1)
- Implement early stopping to prevent overfitting
- Consider batch normalization for stable training

**Scenario 3: Medium dataset (50K), complex patterns, need interpretability**

**Recommendation: Decision Trees (specifically Random Forest or Gradient Boosting)**

*Reasoning:*
- Interpretability requirement strongly favors tree-based methods
- 50K samples provide enough data for stable tree training
- Ensemble methods (Random Forest) can capture complex patterns
- Feature importance analysis available

*Implementation:*
- Use Random Forest for robustness
- Tune max_depth to prevent overfitting
- Analyze feature importances
- Consider SHAP values for detailed explanations

*Alternative consideration:*
- If interpretability is less critical, MLPs might achieve better accuracy
- Could use MLPs with interpretation techniques (LIME, SHAP)

## Related Concepts/Topics
- Algorithm comparison
- Computational complexity
- Scalability analysis
- Trade-offs in machine learning
- Method selection criteria
- Interpretability vs accuracy

## Estimated Time to Answer
15-18 minutes

## Reference
Section 5.1.1.4: Discussion of kernel methods and their capabilities vs MLPs