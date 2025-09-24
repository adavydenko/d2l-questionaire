# Question 8: MLP Architecture Design

## Question Details
- **Question Number:** 8
- **Question Type:** Short Answer/Scenario Analysis
- **Difficulty Level:** Medium (Application)
- **Learning Objective:** Apply knowledge of MLP architecture to design appropriate networks for specific tasks
- **Estimated Time:** 6 minutes

## Question Text
You are designing an MLP for a multi-class image classification task with:
- Input images: 28×28 grayscale (784 features)
- Number of classes: 10
- Training dataset: 50,000 examples

**Design an appropriate MLP architecture by specifying:**
1. Input layer size
2. Number and size of hidden layers (justify your choice)
3. Output layer size and activation function
4. Activation function for hidden layers (justify your choice)

## Correct Answer

**1. Input layer size:** 784 neurons (28 × 28 = 784 flattened pixels)

**2. Hidden layers:** 
- **Recommended:** 1-2 hidden layers with 128-512 neurons each
- **Example:** 784 → 256 → 128 → 10
- **Justification:** 
  - Sufficient capacity for MNIST-like complexity
  - Not too deep to avoid vanishing gradients
  - Gradually reducing size creates a funnel effect

**3. Output layer:** 
- **Size:** 10 neurons (one per class)
- **Activation:** Softmax (for multi-class probability distribution)

**4. Hidden layer activation:** 
- **Choice:** ReLU
- **Justification:**
  - Computationally efficient
  - Mitigates vanishing gradient problem
  - Provides sparse activation
  - Industry standard for hidden layers

## Detailed Explanation

**Architecture rationale:**

**Input layer (784):**
- Each pixel becomes one input feature
- Flattening preserves all spatial information as individual features

**Hidden layer design considerations:**
- **Too few neurons:** May not capture sufficient complexity
- **Too many neurons:** Risk of overfitting, especially with 50k examples
- **Funnel architecture:** Gradually reduces dimensionality toward output

**Alternative valid designs:**
- Single hidden layer: 784 → 512 → 10
- Deeper network: 784 → 512 → 256 → 128 → 10
- Wider network: 784 → 1024 → 10

**Output layer considerations:**
- **Softmax activation:** Ensures outputs sum to 1 (probability distribution)
- **Cross-entropy loss:** Natural pairing with softmax for classification

**Activation function comparison:**
- **ReLU:** Best choice for hidden layers (efficient, gradient-friendly)
- **Sigmoid/Tanh:** Could work but suffer from vanishing gradients
- **Linear:** Would collapse the network to linear model

## Related Concepts
- Network architecture design
- Multi-class classification
- Activation function selection
- Capacity vs complexity trade-offs
- Gradient flow considerations

## References
Sections 5.1.1.2 (Incorporating Hidden Layers), 5.1.2.1 (ReLU Function)