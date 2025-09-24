# Question 11: Application - Model Architecture Decisions

## Question Details
- **Question Number**: 11
- **Type**: Design and Configuration
- **Difficulty Level**: Medium
- **Learning Objective**: Apply architectural understanding to make informed model design decisions
- **Estimated Time**: 7 minutes
- **Related Concepts**: Model architecture, input processing, layer design, scalability

## Question Text
You need to adapt the softmax regression model from the material for three different scenarios:

**Scenario A**: CIFAR-10 (32×32×3 color images, 10 classes)
**Scenario B**: MNIST handwritten digits (28×28 grayscale, 10 classes)  
**Scenario C**: Custom text classification (1000-dimensional feature vectors, 5 classes)

For each scenario, specify:
1. The required model architecture modifications
2. Key considerations for the flatten layer
3. Expected output dimensions at each layer
4. Any framework-specific implementation details

## Expected Answer Elements
Students should provide:
1. **Specific architectural modifications**
2. **Dimension calculations**
3. **Framework implementation details**
4. **Understanding of layer functions**
5. **Scalability considerations**

## Model Answer

### Scenario A: CIFAR-10 (32×32×3 color images)

#### Model Architecture:
```python
# PyTorch
net = nn.Sequential(
    nn.Flatten(),  # Crucial for image data
    nn.LazyLinear(10)  # 10 classes
)

# TensorFlow
net = tf.keras.models.Sequential([
    tf.keras.layers.Flatten(input_shape=(32, 32, 3)),
    tf.keras.layers.Dense(10)
])
```

#### Key Considerations:
- **Flatten layer**: Converts (32, 32, 3) → 3072-dimensional vector
- **Input dimensions**: 32 × 32 × 3 = 3072 features per image
- **Output**: 10 logits for softmax classification
- **Memory impact**: 3072 features × 10 classes = 30,720 parameters (plus bias)

#### Framework Differences:
- **PyTorch**: `nn.LazyLinear` automatically infers 3072 input features
- **TensorFlow**: Must specify `input_shape=(32, 32, 3)` for first layer

### Scenario B: MNIST (28×28 grayscale images)

#### Model Architecture:
```python
# PyTorch
net = nn.Sequential(
    nn.Flatten(),
    nn.LazyLinear(10)
)

# TensorFlow  
net = tf.keras.models.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(10)
])
```

#### Key Considerations:
- **Flatten layer**: Converts (28, 28) → 784-dimensional vector
- **Input dimensions**: 28 × 28 = 784 features per image
- **Output**: 10 logits for digit classification
- **Efficiency**: Smaller parameter count than CIFAR-10 (784 × 10 = 7,840 parameters)

#### Similarity to Material:
This is closest to Fashion-MNIST used in the tutorial, demonstrating the architecture's generalizability across similar image datasets.

### Scenario C: Text Classification (1000-D feature vectors)

#### Model Architecture:
```python
# PyTorch
net = nn.Sequential(
    # No flatten needed - already vectorized
    nn.LazyLinear(5)  # 5 classes
)

# TensorFlow
net = tf.keras.models.Sequential([
    tf.keras.layers.Dense(5, input_shape=(1000,))
])
```

#### Key Considerations:
- **No flatten layer needed**: Input is already in vector format
- **Input dimensions**: 1000 features per text sample
- **Output**: 5 logits for text categories
- **Parameters**: 1000 × 5 = 5,000 parameters (plus bias)
- **Preprocessing assumption**: Text must be pre-vectorized (TF-IDF, embeddings, etc.)

### Architectural Analysis Across Scenarios

#### Dimension Flow Summary:
- **CIFAR-10**: (32,32,3) → Flatten → (3072) → Linear → (10)
- **MNIST**: (28,28) → Flatten → (784) → Linear → (10)
- **Text**: (1000) → Linear → (5)

#### Framework-Specific Considerations:

**PyTorch Advantages**:
- `nn.LazyLinear` adapts automatically to input dimensions
- More flexible for research and experimentation
- Explicit control over each component

**TensorFlow Advantages**:
- Clear input shape specification aids debugging
- Better integration with production pipelines
- More comprehensive error checking for dimension mismatches

### Scalability Implications

#### Parameter Count Impact:
- **CIFAR-10**: 30,720 parameters (largest)
- **MNIST**: 7,840 parameters (medium)
- **Text**: 5,000 parameters (smallest)

#### Memory and Training Considerations:
- Higher-dimensional inputs require more memory and computation
- Larger parameter counts increase overfitting risk
- May need regularization for high-dimensional scenarios

### Connection to Material Concepts

This question extends the Fashion-MNIST example from the material to demonstrate:
1. **Architectural flexibility**: Same basic pattern works across domains
2. **Dimension management**: Critical importance of flatten layer for image data
3. **Framework portability**: Concepts transfer across PyTorch/TensorFlow
4. **Scalability awareness**: Understanding parameter count implications

### Reference to Material:
This analysis builds on the "Concise Model Definition" section, extending the Fashion-MNIST architecture to other domains while maintaining the core principles demonstrated in the tutorial.