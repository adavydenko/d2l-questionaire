# Question 3: Foundational - Framework APIs

## Question Details
- **Question Number**: 3
- **Type**: Fill in the Blank
- **Difficulty Level**: Easy
- **Learning Objective**: Recall specific API calls for different deep learning frameworks
- **Estimated Time**: 2 minutes
- **Related Concepts**: PyTorch, TensorFlow, framework APIs, model definition

## Question Text
Complete the following framework-specific implementations for defining a softmax regression model. Write only the missing layer or function name (do not include parentheses or arguments).

1. **PyTorch**: `nn.Sequential(nn.______(), nn.LazyLinear(num_outputs))`

2. **TensorFlow**: `tf.keras.models.Sequential([tf.keras.layers.______(), tf.keras.layers.Dense(num_outputs)])`

3. **PyTorch Loss Function**: `F._______(Y_hat, Y, reduction='mean')`

## Detailed Explanation

**Correct Answers:** 1. `Flatten` 2. `Flatten` 3. `cross_entropy`

### Answer 1 - PyTorch Flatten:
`nn.Flatten()` is used to reshape the input tensor from its original dimensions (e.g., 28×28 for images) into a 1D vector that can be fed into the linear layer. This is essential for converting image data into the format expected by a fully connected layer.

### Answer 2 - TensorFlow Flatten:
`tf.keras.layers.Flatten()` serves the same purpose as PyTorch's version - it flattens the input tensor while preserving the batch dimension. This is a common preprocessing step in neural networks when transitioning from convolutional to dense layers.

### Answer 3 - Cross-Entropy Loss:
`F.cross_entropy()` is PyTorch's combined softmax and cross-entropy loss function. It's numerically stable because it computes the loss directly from logits without explicitly computing the softmax probabilities, avoiding potential overflow/underflow issues.

### Reference to Material:
These API calls are demonstrated in the "Concise Model Definition" section, showing how high-level APIs simplify model construction across different frameworks.