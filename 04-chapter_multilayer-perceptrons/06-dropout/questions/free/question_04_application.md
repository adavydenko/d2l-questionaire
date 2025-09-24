# Question 4 - Application

## Question Details
- **Question Number:** 4
- **Question Type:** Scenario-based Multiple Choice
- **Difficulty Level:** Medium
- **Learning Objective:** Students can apply dropout knowledge to choose appropriate dropout rates for different layers
- **Estimated Time:** 4 minutes
- **Related Topics:** Layer-wise Dropout, Network Architecture, Hyperparameter Selection

## Question Text
You are designing a 3-layer MLP for image classification with the following architecture:
- Input layer: 784 features (28x28 images)
- Hidden layer 1: 512 neurons
- Hidden layer 2: 256 neurons  
- Output layer: 10 classes

Based on best practices mentioned in the material, which dropout configuration would be most appropriate?

A) dropout_1 = 0.8, dropout_2 = 0.8 (high dropout for both hidden layers)
B) dropout_1 = 0.2, dropout_2 = 0.5 (lower dropout closer to input)
C) dropout_1 = 0.5, dropout_2 = 0.2 (higher dropout closer to input)
D) dropout_1 = 0.0, dropout_2 = 0.0 (no dropout)

## Answer
**Correct Answer:** B) dropout_1 = 0.2, dropout_2 = 0.5 (lower dropout closer to input)

## Detailed Explanation

**Why B is correct:**
The material states: "A common choice is to set a lower dropout probability closer to the input layer." This principle suggests:
- Early layers (closer to input) should have lower dropout rates
- Later layers (closer to output) can have higher dropout rates
- Option B follows this pattern: 0.2 < 0.5

**Reasoning behind this practice:**
1. **Input preservation:** Early layers extract fundamental features from raw input data
2. **Feature hierarchy:** Later layers combine these features into more complex representations
3. **Redundancy increase:** Deeper layers often have more redundant representations that can tolerate higher dropout

**Why other options are incorrect:**
- **A) Incorrect:** 0.8 dropout is extremely high and would likely hurt performance significantly
- **C) Incorrect:** This violates the principle of lower dropout closer to input (0.5 > 0.2)
- **D) Incorrect:** No regularization could lead to overfitting, especially with this architecture size

**Practical considerations:**
- The example in the material uses dropout_1=0.5, dropout_2=0.5 for demonstration
- Real applications often use values like 0.1-0.3 for early layers and 0.3-0.7 for later layers
- The exact values should be tuned based on validation performance

**Related Concepts:**
- Hyperparameter tuning
- Feature hierarchy in neural networks
- Layer-wise regularization strategies
