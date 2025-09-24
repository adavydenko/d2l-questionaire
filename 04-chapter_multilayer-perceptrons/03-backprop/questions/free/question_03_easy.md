# Question 3: Regularization Term Identification

## Question Details
- **Question Number**: 3
- **Question Type**: Fill-in-the-blank
- **Difficulty Level**: Easy
- **Learning Objective**: Test recall of regularization term formula and purpose
- **Estimated Time**: 2 minutes
- **Related Concepts**: L2 regularization, Frobenius norm, overfitting prevention

## Question Text
Complete the following statement about the regularization term in the neural network model:

The L₂ regularization term is defined as s = _______ where λ is the _______ and the Frobenius norm is applied to _______.

**Options for blanks:**
1. First blank: 
   - A) λ/2(||W⁽¹⁾||²F + ||W⁽²⁾||²F)
   - B) λ(||W⁽¹⁾||F + ||W⁽²⁾||F)
   - C) λ||W⁽¹⁾||²F||W⁽²⁾||²F

2. Second blank:
   - A) learning rate
   - B) hyperparameter
   - C) activation function

3. Third blank:
   - A) the weight matrices
   - B) the input vectors
   - C) the activation functions

## Correct Answer
1. **A) λ/2(||W⁽¹⁾||²F + ||W⁽²⁾||²F)**
2. **B) hyperparameter**
3. **A) the weight matrices**

## Detailed Explanation

### Complete Correct Statement:
"The L₂ regularization term is defined as s = **λ/2(||W⁽¹⁾||²F + ||W⁽²⁾||²F)** where λ is the **hyperparameter** and the Frobenius norm is applied to **the weight matrices**."

### Explanation:
- **First blank**: The exact formula includes the factor 1/2 and sums the squared Frobenius norms of both weight matrices
- **Second blank**: λ (lambda) is a hyperparameter that controls the strength of regularization
- **Third blank**: The Frobenius norm is applied to the weight matrices W⁽¹⁾ and W⁽²⁾ to penalize large weights

### Purpose of Regularization:
The regularization term prevents overfitting by penalizing large weight values, encouraging the model to learn simpler patterns that generalize better.

### Reference to Material:
Equation 5.3.5: "s = λ/2(||W⁽¹⁾||²F + ||W⁽²⁾||²F), where the Frobenius norm of the matrix is simply the ℓ₂ norm applied after flattening the matrix into a vector."
