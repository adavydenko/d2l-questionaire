# Question 3: Architecture Specifications

## Question Details
- **Question Number:** 3
- **Type:** Fill-in-the-blank
- **Difficulty Level:** Easy
- **Learning Objective:** Recall specific architectural parameters for the Fashion-MNIST MLP
- **Estimated Time:** 2 minutes
- **Related Concepts:** Input dimensions, hidden layer size, output dimensions

## Question Text

Complete the following specifications for the MLP implementation used with Fashion-MNIST dataset:

1. Input layer size: _______ (flattened image dimensions)
2. Hidden layer size: _______ units
3. Output layer size: _______ (number of classes)
4. Activation function used: _______
5. Weight initialization standard deviation: _______

## Correct Answer

1. Input layer size: **784** (flattened image dimensions)
2. Hidden layer size: **256** units  
3. Output layer size: **10** (number of classes)
4. Activation function used: **ReLU**
5. Weight initialization standard deviation: **0.01**

## Detailed Explanation

**Answer breakdown:**

1. **784:** Fashion-MNIST images are 28×28 pixels, flattened to 784-dimensional vectors
2. **256:** The hidden layer uses 256 units (this is a hyperparameter that can be adjusted)
3. **10:** Fashion-MNIST has 10 clothing categories (T-shirt, Trouser, Pullover, etc.)
4. **ReLU:** Rectified Linear Unit activation function max(0, x) is used in the hidden layer
5. **0.01:** Standard deviation for normal distribution used in weight initialization

**Key architectural choices:**
- **784 → 256 → 10:** This creates a bottleneck architecture that learns compressed representations
- **ReLU activation:** Provides nonlinearity while being computationally efficient
- **256 hidden units:** Often chosen as powers of 2 for computational efficiency

**Why these specifications matter:** These parameters define the model's capacity and computational requirements. The hidden layer size (256) provides sufficient capacity for Fashion-MNIST while remaining computationally manageable.
