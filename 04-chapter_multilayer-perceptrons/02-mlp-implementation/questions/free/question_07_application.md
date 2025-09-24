# Question 7: Application (Medium)

## Question Type: Problem-Solving with Hyperparameters
## Difficulty Level: Medium
## Learning Objective: Apply understanding of hyperparameter effects and model configuration
## Estimated Time: 8-10 minutes

## Question:
You are tasked with improving the baseline MLP model performance on Fashion-MNIST. The baseline configuration is:
- Input: 784 features
- Hidden units: 256
- Output: 10 classes
- Learning rate: 0.1
- Batch size: 256
- Epochs: 10

**Scenario:** Your baseline model achieves 85% accuracy, but you need to reach at least 90% accuracy.

**Part A:** Suggest three specific hyperparameter modifications that could improve performance, explaining the rationale behind each.

**Part B:** The exercises mention that "inserting a hidden layer with a single neuron" is a bad idea. Explain why this would be problematic and what could go wrong.

**Part C:** Propose a systematic approach for hyperparameter optimization that balances computational cost with thorough exploration.

## Correct Answer:

### Part A: Hyperparameter Improvements

**1. Increase Hidden Layer Size (e.g., 256 → 512 or 1024)**
- **Rationale:** More parameters allow the model to learn more complex representations
- **Trade-off:** Increased computational cost and potential overfitting
- **Why it helps:** Fashion-MNIST has complex visual patterns that benefit from larger representational capacity

**2. Add Additional Hidden Layers (e.g., 1 → 2 or 3 layers)**
- **Rationale:** Deeper networks can learn hierarchical features
- **Configuration example:** 784 → 512 → 256 → 10
- **Why it helps:** Multiple layers can capture both low-level and high-level features in clothing images

**3. Adjust Learning Rate (e.g., 0.1 → 0.01 or adaptive scheduling)**
- **Rationale:** Current learning rate might be too aggressive, causing overshooting
- **Alternative:** Start with 0.1 and decay by 0.1 every 3 epochs
- **Why it helps:** More careful optimization can find better local minima

**Bonus Suggestions:**
- **Increase epochs:** 10 → 20-50 epochs for better convergence
- **Batch size adjustment:** Smaller batches (128) for better gradient estimates

### Part B: Why Single Neuron Hidden Layer is Problematic

**Information Bottleneck:**
- A single neuron can only learn one linear combination of input features
- Severely limits the model's representational capacity
- **Example:** 784 → 1 → 10 forces all information through a single scalar value

**What Goes Wrong:**
1. **Underfitting:** Model cannot learn complex patterns in the data
2. **Poor feature representation:** Cannot capture multiple important feature combinations
3. **Gradient flow issues:** Single neuron becomes a critical bottleneck for backpropagation
4. **Performance degradation:** Likely performs worse than even linear models

**Mathematical perspective:** The hidden layer output becomes a scalar, reducing the 784-dimensional input to just 1 dimension before mapping to 10 outputs.

### Part C: Systematic Hyperparameter Optimization

**Phase 1: Coarse Grid Search**
- Test major architectural choices:
  - Hidden sizes: [128, 256, 512, 1024]
  - Number of layers: [1, 2, 3]
  - Learning rates: [0.01, 0.1, 0.2]
- Use fewer epochs (5-10) for quick evaluation

**Phase 2: Refined Search**
- Focus on promising regions from Phase 1
- Use more epochs (15-20) for better evaluation
- Fine-tune learning rate scheduling

**Phase 3: Final Validation**
- Test top 3-5 configurations with full training (30+ epochs)
- Use techniques like early stopping to prevent overfitting
- Cross-validation for robust performance estimates

**Computational Efficiency Tips:**
- Use smaller datasets for initial screening
- Parallel training of different configurations
- Early stopping based on validation performance
- Bayesian optimization tools for automated search

## Related Concepts:
- Hyperparameter optimization
- Model capacity and representational power
- Bias-variance tradeoff
- Systematic experimentation
- Deep learning best practices

## Reference to Material:
Direct reference to exercises in section 5.2.4, particularly exercises 1, 2, 3, and 5 regarding hyperparameter effects and optimization strategies.