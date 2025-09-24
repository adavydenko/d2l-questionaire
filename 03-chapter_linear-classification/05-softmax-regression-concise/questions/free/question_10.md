# Question 10

**Type:** Case Study Analysis  
**Difficulty Level:** Medium  
**Learning Objective:** Evaluate model performance and suggest improvements based on training curves

## Question Text

A data scientist trains a softmax regression model on Fashion-MNIST and observes the following training behavior:

- **Epochs 1-3:** Training loss decreases rapidly from 2.3 to 0.8, validation accuracy increases from 10% to 75%
- **Epochs 4-7:** Training loss continues to decrease slowly to 0.6, validation accuracy plateaus around 76%
- **Epochs 8-10:** Training loss decreases to 0.4, but validation accuracy starts decreasing to 74%

**Part A:** Diagnose what is happening during each phase of training.  
**Part B:** What specific actions would you recommend to improve the model's performance?  
**Part C:** How does this relate to the material's discussion about training epochs?

## Correct Answer

**Part A: Training Phase Diagnosis**

**Epochs 1-3: Healthy Learning**
- Model is learning meaningful patterns
- Both training loss and validation accuracy improve significantly
- Good convergence behavior, no signs of overfitting

**Epochs 4-7: Plateau Phase**
- Model reaching its capacity limit for this architecture
- Validation accuracy plateaus suggest model has learned most learnable patterns
- Still healthy training with no overfitting signs

**Epochs 8-10: Overfitting**
- Training loss continues to decrease while validation accuracy decreases
- Classic overfitting pattern: memorizing training data
- Model performance degrades on unseen data

**Part B: Recommended Actions**

1. **Early Stopping:**
   - Stop training around epoch 6-7 when validation accuracy plateaus
   - Implement validation monitoring and automatic stopping

2. **Regularization Techniques:**
   - Add dropout layers: `nn.Dropout(0.2)` before the linear layer
   - Implement weight decay in optimizer: `torch.optim.SGD(params, lr=0.1, weight_decay=1e-4)`

3. **Learning Rate Adjustment:**
   - Reduce learning rate after epoch 6: learning rate scheduling
   - Example: `torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)`

4. **Architecture Modifications:**
   - Consider slightly more complex model if underfitting is suspected
   - Or simpler model if overfitting persists

**Part C: Connection to Material**

The material's Exercise 3 specifically asks: "Increase the number of epochs for training. Why might the validation accuracy decrease after a while? How could we fix this?"

This directly relates to our observation:
- **Why validation accuracy decreases:** Overfitting occurs when training continues beyond the optimal point
- **How to fix:** Early stopping, regularization, or learning rate reduction

## Detailed Explanation

**Practical Insights:**
- **75-76% accuracy** on Fashion-MNIST is reasonable for basic softmax regression
- **Overfitting after epoch 7** is common without regularization
- **Training curve analysis** is crucial for practical deep learning

**Real-world Application:**
This pattern is extremely common in practice and represents a fundamental ML concept that applies beyond softmax regression to all neural network training.

## Estimated Time to Answer
6 minutes

## Related Concepts/Topics
- Overfitting and underfitting
- Early stopping techniques
- Regularization methods
- Learning rate scheduling
- Model validation strategies