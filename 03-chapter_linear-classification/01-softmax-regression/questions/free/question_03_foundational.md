# Question 3: Cross-Entropy Loss Function

**Type:** Fill-in-the-blank  
**Difficulty Level:** Easy  
**Learning Objective:** Test recall of cross-entropy loss formula and purpose

## Question:
In softmax regression, the cross-entropy loss function is used to measure the _______ between the predicted probability distribution and the true class labels. The mathematical formula for cross-entropy loss for a single example is L = -Σᵢ yᵢ log(______), where the argument of the logarithm is the softmax-predicted probability for class i, and yᵢ is the _______ (i.e., 1 for the correct class and 0 for all others).

## Correct Answer:
1. difference (or distance/dissimilarity)
2. ŷᵢ (the predicted probability for class i from the softmax output)
3. true label (one-hot encoded indicator for the correct class)

## Detailed Explanation:
The cross-entropy loss function measures the **difference** between two probability distributions - the true distribution (one-hot encoded labels) and the predicted distribution (softmax output).

The complete formula is: L = -Σᵢ yᵢ log(ŷᵢ)

Where:
- yᵢ is the **true label** (1 for correct class, 0 for others in one-hot encoding)
- ŷᵢ is the **predicted probability** from softmax
- The negative sign ensures the loss is positive (since log probabilities are negative)

This loss function penalizes predictions that are far from the true labels and rewards confident correct predictions.

## Related Concepts:
- Information theory
- Probability distributions
- One-hot encoding
- Loss minimization

**Estimated Time:** 2 minutes

**Reference:** Cross-entropy loss definition from d2l.ai Chapter 4.1