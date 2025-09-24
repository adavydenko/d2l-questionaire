# Question 2: Activation Function Purpose

**Question Type:** Fill-in-the-blank  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of why activation functions are necessary in MLPs

## Question

Complete the following statement:

"Without activation functions, adding hidden layers to a neural network would be _______ because the composition of _______ transformations is still a _______ transformation."

Options for blanks: {useless, linear, affine, nonlinear, beneficial, exponential}

## Correct Answer
"Without activation functions, adding hidden layers to a neural network would be **useless** because the composition of **affine** transformations is still a **affine** transformation."

## Explanation

This question tests the fundamental understanding of why activation functions are crucial in neural networks. 

**Key Points:**
- Without activation functions, each layer performs only an affine transformation (linear transformation + bias)
- The composition of multiple affine transformations can always be collapsed into a single affine transformation
- This means that a deep network without activation functions has the same representational power as a single-layer network
- The mathematical proof is shown in equation 5.1.2: W = W⁽¹⁾W⁽²⁾ and b = b⁽¹⁾W⁽²⁾ + b⁽²⁾

## Related Concepts/Topics
- Linear algebra
- Function composition
- Activation functions
- Network expressivity
- Universal approximation

## Estimated Time to Answer
3-4 minutes

## Reference
Section 5.1.1.3: "An affine function of an affine function is itself an affine function. Moreover, our linear model was already capable of representing any affine function."