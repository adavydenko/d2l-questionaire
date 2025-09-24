# Question 10: Network Architecture Design Trade-offs

**Question Type:** Case Study Analysis  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to analyze trade-offs in network design decisions

## Question

You need to design an MLP for a classification task with the following constraints:
- Dataset: 50,000 training examples with 1,000 input features
- Target: 20 output classes
- Computational budget: Limited (mobile deployment)
- Accuracy requirement: High

You are considering two architectures:

**Architecture A:** Wide and shallow
- Input → Hidden(2000 units) → Output(20 units)
- Parameters: ≈1,000 × 2000 + 2000 × 20 = 2,040,000

**Architecture B:** Deep and narrow  
- Input → Hidden₁(400) → Hidden₂(200) → Hidden₃(100) → Output(20)
- Parameters: ≈1,000 × 400 + 400 × 200 + 200 × 100 + 100 × 20 = 502,000

**Analyze each architecture considering:**
1. Parameter efficiency
2. Computational complexity
3. Representation capability  
4. Training considerations
5. Which would you recommend and why?

## Expected Answer

**Analysis:**

**1. Parameter Efficiency:**
- **Architecture A:** 2,040,000 parameters
- **Architecture B:** 502,000 parameters
- **Winner: Architecture B** - 4x fewer parameters, better for mobile deployment

**2. Computational Complexity:**

**Architecture A:**
- Forward pass: 1,000 × 2000 + 2000 × 20 = 2,040,000 operations
- Memory: Store 2,000 hidden activations per sample

**Architecture B:**
- Forward pass: 1,000 × 400 + 400 × 200 + 200 × 100 + 100 × 20 = 502,000 operations
- Memory: Store 400 + 200 + 100 = 700 hidden activations per sample

**Winner: Architecture B** - Significantly lower computational cost

**3. Representation Capability:**

**Architecture A:**
- Single hidden layer limits to learning combinations of input features
- Wide layer can capture many feature interactions simultaneously
- Limited hierarchical representation

**Architecture B:**
- Multiple layers enable hierarchical feature learning
- Lower layers learn simple patterns, higher layers learn complex combinations
- More expressive despite fewer parameters (depth vs width trade-off)
- Can capture more complex decision boundaries

**Winner: Architecture B** - Better hierarchical representation

**4. Training Considerations:**

**Architecture A:**
- Easier to train (fewer layers, less gradient flow issues)
- Less prone to vanishing gradients
- Fewer hyperparameters to tune

**Architecture B:**
- More complex training (need proper initialization, learning rates)
- Potential gradient flow issues through 4 layers
- More hyperparameters (layer-specific learning rates, regularization)
- May require techniques like batch normalization

**Winner: Architecture A** - Simpler training

**5. Recommendation:**

**Recommended: Architecture B**

**Reasoning:**
1. **Constraint Priority:** Mobile deployment makes parameter/computation efficiency critical
2. **Modern Techniques:** Training deep networks is well-understood with proper techniques
3. **Performance:** Hierarchical representations often outperform wide shallow networks
4. **Scalability:** Easier to adjust depth than dramatically change width

**Implementation Recommendations:**
- Use ReLU activations to mitigate vanishing gradients
- Apply He initialization for better gradient flow
- Consider batch normalization between layers
- Use dropout for regularization if overfitting occurs
- Monitor gradient norms during training

**Alternative Considerations:**
- If training resources are extremely limited, Architecture A might be preferable
- Could try intermediate solutions (e.g., 2 layers with 600-300 units)
- Consider techniques like knowledge distillation for deployment

## Related Concepts/Topics
- Network architecture design
- Parameter efficiency
- Computational complexity
- Depth vs width trade-offs
- Mobile deployment constraints
- Hierarchical representation learning

## Estimated Time to Answer
12-15 minutes

## Reference
Section 5.1.1.4: "we can approximate many functions much more compactly by using deeper (rather than wider) networks"