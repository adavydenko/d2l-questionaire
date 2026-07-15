# Question 6: Dropout Configuration for Specific Architecture

## Question Details
- **Question Number**: 6
- **Question Type**: Multiple Choice with Justification
- **Difficulty Level**: Medium
- **Category**: Application (40%)
- **Estimated Time**: 4-5 minutes

## Learning Objective
Test ability to configure dropout appropriately for different neural network architectures.

## Question
You are designing a neural network with the following architecture for text classification:

```
Input Layer (vocabulary_size=10000)
↓
Embedding Layer (embedding_dim=128)
↓
LSTM Layer (hidden_size=256)
↓
Fully Connected Layer 1 (256 → 128)
↓
Fully Connected Layer 2 (128 → 64)
↓
Output Layer (64 → num_classes)
```

Assume the goal is to apply regularization at **every trainable layer** (embedding, LSTM, FC1, FC2) to reduce co-adaptation throughout the full network hierarchy, and that dropout rates should increase progressively from input-adjacent layers toward the output. Which configuration best satisfies both constraints?

**A)** Apply 0.5 dropout to all layers uniformly
**B)** Apply 0.2 dropout to embedding, 0.3 to LSTM, 0.4 to FC1, 0.5 to FC2
**C)** Apply 0.5 dropout only to the fully connected layers
**D)** Apply 0.1 dropout to embedding, 0.5 to LSTM, 0.3 to FC1, 0.2 to FC2

**Justify your choice by explaining the reasoning behind the dropout configuration.**

## Correct Answer
**B) Apply 0.2 dropout to embedding, 0.3 to LSTM, 0.4 to FC1, 0.5 to FC2**

## Answer Explanation

### Why B is Correct:

**Layer-by-Layer Rationale**:

1. **Embedding Layer (0.2)**: 
   - Low dropout preserves word representations
   - Embeddings are foundational features needed by subsequent layers
   - Too much dropout here destroys semantic information

2. **LSTM Layer (0.3)**:
   - Moderate dropout prevents overfitting in recurrent connections
   - RNNs are prone to overfitting due to parameter sharing over time
   - Not too high to avoid disrupting sequential dependencies

3. **FC1 Layer (0.4)**:
   - Higher dropout as we move toward output
   - Fully connected layers are most prone to overfitting
   - Helps prevent co-adaptation of dense connections

4. **FC2 Layer (0.5)**:
   - Highest dropout in the final hidden layer
   - Last chance to prevent overfitting before classification
   - Forces robust feature learning

### Why Other Options are Incorrect:

- **A) Incorrect**: Uniform dropout ignores the different roles of layers
- **C) Incorrect**: Applies dropout only to FC layers and therefore violates the question's explicit requirement to regularize *every* trainable layer. While FC-only dropout is sometimes used in practice, it leaves embedding and LSTM co-adaptation unaddressed and does not satisfy the progressively increasing rate constraint.
- **D) Incorrect**: Decreasing dropout toward output is counterproductive

### General Principle:
Dropout probability should generally **increase** as you move from input to output layers, with considerations for layer-specific characteristics.

## Related Concepts
- Architecture-specific regularization
- Embedding layer properties
- Recurrent neural network regularization
- Layer-wise dropout strategies
- Text classification pipeline

## Reference from Material
Applies the principle: "Different dropout probabilities (p) can be set for different layers, commonly with lower probabilities for layers closer to the input."