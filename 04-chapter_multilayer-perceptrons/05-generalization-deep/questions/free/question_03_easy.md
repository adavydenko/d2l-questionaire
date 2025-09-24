# Question 3: Foundational Knowledge

**Type:** Fill in the blank  
**Difficulty Level:** Easy  
**Learning Objective:** Test recall of specific regularization techniques and patience criterion

## Question Text
Complete the following statements about regularization in deep learning:

1. The technique of constraining the number of training epochs rather than directly constraining weight values is called ____________.

2. The criterion used to determine when to stop training, typically by monitoring validation error and stopping when it hasn't decreased by more than ε for some number of epochs, is called the ____________ criterion.

3. The two main types of weight decay regularization are ____________ regularization (L2 penalty) and ____________ regularization (L1 penalty).

## Correct Answer
1. **early stopping**
2. **patience**
3. **ridge**, **lasso**

## Detailed Explanation
1. **Early stopping** is a classic technique for regularizing deep neural networks where instead of directly constraining weight values, one constrains the number of epochs of training. This prevents the model from overfitting by stopping training before it begins to memorize noise in the data.

2. **Patience criterion** is the most common way to determine the stopping point in early stopping. The algorithm monitors validation error throughout training and cuts off training when validation error hasn't decreased by more than some small amount ε for a specified number of epochs.

3. **Ridge regularization** uses an L2 penalty (sum of squares of weights) while **lasso regularization** uses an L1 penalty (sum of absolute values of weights). Both add a regularization term to the loss function to penalize large weight values.

## Estimated Time to Answer
4-5 minutes

## Related Concepts/Topics
- Regularization techniques
- Early stopping
- Weight decay
- L1/L2 penalties
- Overfitting prevention