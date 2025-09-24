# Question 6: Minibatch Stochastic Gradient Descent

**Question Type**: Multiple Choice  
**Difficulty Level**: Easy  
**Learning Objective**: Test basic understanding of minibatch SGD and its advantages  
**Estimated Time**: 4 minutes  
**Related Concepts**: Optimization, Gradient Descent, Minibatch Processing

## Question:

Why is minibatch stochastic gradient descent (SGD) preferred over using the entire dataset for each parameter update?

A) It always finds the global minimum faster  
B) It requires less memory and provides good balance between computational efficiency and statistical properties  
C) It guarantees better final model accuracy  
D) It eliminates the need for a validation dataset  

## Correct Answer:
B) It requires less memory and provides good balance between computational efficiency and statistical properties

## Explanation:

**Correct Answer (B)**: Minibatch SGD offers practical advantages:
- **Memory efficiency**: Only loads a small batch (32-256 examples) at a time
- **Computational speed**: Leverages vectorized operations without overwhelming memory
- **Statistical balance**: Provides good gradient estimates without excessive noise
- **Hardware compatibility**: Works well with GPU parallel processing

**Why Other Options Are Incorrect**:
- **A**: Minibatch SGD doesn't guarantee faster convergence to global minimum; it may oscillate more than full-batch gradient descent
- **C**: Final accuracy depends on many factors; minibatch size affects training dynamics but doesn't guarantee better performance
- **D**: Validation datasets are still essential for hyperparameter tuning and preventing overfitting

**Comparison of Gradient Descent Variants**:

1. **Full-batch Gradient Descent**:
   - Uses entire dataset per update
   - Smooth convergence but slow for large datasets
   - High memory requirements

2. **Stochastic Gradient Descent (single example)**:
   - Updates after each example
   - Very noisy updates, inefficient I/O
   - Poor hardware utilization

3. **Minibatch SGD**:
   - Best of both worlds
   - Recommended batch sizes: 32, 64, 128, 256
   - Industry standard for deep learning

**Practical Tip**: Start with batch size 32-64 and increase if you have enough memory. Powers of 2 often work better with hardware optimization.
