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

Based on best practices for layer-wise dropout selection, which dropout configuration would be most appropriate?

A) dropout_1 = 0.8, dropout_2 = 0.8 (high dropout for both hidden layers)
B) dropout_1 = 0.2, dropout_2 = 0.5 (lower dropout closer to input)
C) dropout_1 = 0.5, dropout_2 = 0.2 (higher dropout closer to input)
D) dropout_1 = 0.0, dropout_2 = 0.0 (no dropout)

## Answer
**Correct Answer:** B) dropout_1 = 0.2, dropout_2 = 0.5 (lower dropout closer to input)

## Detailed Explanation

**Why B is correct:**
A common heuristic is to use lower dropout probabilities in layers closer to the input and higher probabilities in deeper layers. This is the exact configuration the d2l.ai dropout chapter uses in its own implementation (`dropout1, dropout2 = 0.2, 0.5`), and it goes back to Srivastava et al. (2014), who applied roughly p=0.2 near the input and p=0.5 on hidden layers. The rationale:
- Early layers extract low-level features directly from the raw input; excessive dropout here destroys too much signal before any useful representation is built
- Deeper layers learn increasingly abstract, redundant representations that can tolerate—and benefit from—stronger regularization
- Option B (dropout_1=0.2, dropout_2=0.5) follows this gradient: 0.2 near the input, 0.5 deeper

Note: this is a starting heuristic, not a law — final rates should always be tuned on validation data.

**Why other options are incorrect:**
- **A) Incorrect:** 0.8 dropout in both layers is far too aggressive and would destroy too many activations, severely hurting training
- **C) Incorrect:** Sets higher dropout (0.5) in the layer closer to the input and lower dropout (0.2) in the deeper layer — the reverse of the recommended pattern
- **D) Incorrect:** No regularization risks overfitting on a network of this size relative to many standard datasets

**Practical considerations:**
- Common starting ranges: 0.1–0.3 for layers closer to the input, 0.3–0.5 for deeper hidden layers
- The exact values should always be tuned based on validation performance

**Related Concepts:**
- Hyperparameter tuning
- Feature hierarchy in neural networks
- Layer-wise regularization strategies
