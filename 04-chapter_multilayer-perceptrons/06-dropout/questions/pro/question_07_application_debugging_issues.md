# Question 7: Debugging Dropout-Related Training Issues

## Question Details
- **Question Number**: 7
- **Question Type**: Scenario-based Problem Solving
- **Difficulty Level**: Medium
- **Category**: Application (40%)
- **Estimated Time**: 6-8 minutes

## Learning Objective
Test ability to diagnose and solve training problems related to incorrect dropout implementation or configuration.

## Question
A student implements dropout in their neural network but encounters the following issues:

**Scenario 1**: The model performs well during training but significantly worse during testing, even worse than expected.

**Scenario 2**: The training loss oscillates wildly and doesn't converge smoothly.

**Scenario 3**: The model performs poorly during both training and testing, with very slow learning.

For each scenario, identify the most likely dropout-related cause and provide a specific solution.

## Expected Answer

### Scenario 1: Poor Test Performance
**Most Likely Cause**: **Dropout is enabled during testing** or **missing rescaling during training**

**Diagnosis**:
- If dropout is active during testing, the model randomly drops neurons, causing inconsistent and poor predictions
- If rescaling is missing during training, the model learns with artificially low activations but tests with full activations

**Solution**:
1. **Ensure dropout is disabled during testing/inference**:
   ```python
   model.eval()  # PyTorch
   # or
   model.training = False  # Manual control
   ```
2. **Verify rescaling is applied during training**:
   ```python
   h_prime = h / (1 - dropout_prob)  # For kept neurons
   ```

### Scenario 2: Oscillating Training Loss
**Most Likely Cause**: **Dropout probability is too high** or **incorrect rescaling**

**Diagnosis**:
- Very high dropout (e.g., >0.7) causes too much randomness
- Incorrect rescaling leads to inconsistent activation magnitudes
- The model can't find stable gradients due to excessive noise

**Solution**:
1. **Reduce dropout probabilities**:
   - Start with 0.2-0.5 for hidden layers
   - Gradually increase if overfitting persists
2. **Verify rescaling implementation**:
   - Check that kept neurons are properly scaled
   - Ensure expectation invariance: E[h'] = h

### Scenario 3: Poor Performance Overall
**Most Likely Cause**: **Dropout probability is too high** (underfitting)

**Diagnosis**:
- Excessive dropout prevents the model from learning useful patterns
- Too much regularization leads to underfitting
- The model lacks sufficient capacity to learn from data

**Solution**:
1. **Reduce dropout probabilities**:
   - Try 0.1-0.3 for hidden layers
   - Consider removing dropout from early layers
2. **Progressive adjustment**:
   - Start with no dropout, then gradually add it
   - Monitor both training and validation performance
3. **Alternative approach**:
   - Use other regularization techniques (weight decay, batch norm)
   - Increase model capacity if needed

## Related Concepts
- Training vs. inference modes
- Regularization vs. underfitting
- Hyperparameter tuning
- Debugging neural networks
- Model capacity and complexity

## Reference from Material
Applies understanding of "Training-only application" and the mathematical requirement that "E[h'] = h" for proper dropout implementation.