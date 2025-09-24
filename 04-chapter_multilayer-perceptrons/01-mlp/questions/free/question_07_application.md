# Question 7: Choosing Activation Functions

**Question Type:** Scenario-based Short Answer  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to apply knowledge of activation functions to practical scenarios

## Question

You are designing a neural network for the following three tasks. For each task, recommend the most appropriate activation function for the **output layer** and provide a brief justification:

**Task A:** Binary classification (spam vs. not spam email detection)  
**Task B:** Multi-class classification (recognizing handwritten digits 0-9)  
**Task C:** Regression (predicting house prices)

**Additional question:** Which activation function would you recommend for hidden layers in all three cases, and why?

## Expected Answer

**Task A - Binary Classification:**
- **Activation:** Sigmoid
- **Justification:** Sigmoid outputs values in (0,1) which can be interpreted as probabilities. For binary classification, we need P(class=1), and sigmoid naturally provides this.

**Task B - Multi-class Classification:**
- **Activation:** Softmax
- **Justification:** Softmax ensures all outputs sum to 1 and are positive, creating a proper probability distribution over the 10 classes (digits 0-9).

**Task C - Regression:**
- **Activation:** None (linear) or custom depending on range
- **Justification:** For regression, we typically want the network to output any real value. If the target has a specific range (e.g., prices are always positive), we might use ReLU or a scaled sigmoid.

**Hidden Layers (all tasks):**
- **Activation:** ReLU
- **Justification:** 
  - Computationally efficient (simple max operation)
  - Helps mitigate vanishing gradient problem
  - Good empirical performance across many tasks
  - Sparse activation (many neurons output 0)
  - Well-behaved derivatives for optimization

## Detailed Explanation

**Key Principles for Output Layer Selection:**
1. **Match the output to the task requirements**
2. **Consider the interpretation needed** (probabilities, raw values, etc.)
3. **Ensure mathematical compatibility** with the loss function

**Why ReLU for Hidden Layers:**
- Avoids vanishing gradient problems of sigmoid/tanh
- Computationally simple
- Promotes sparsity
- Strong empirical results

**Alternative Considerations:**
- Leaky ReLU or ELU if dead neurons become a problem
- Tanh if zero-centered outputs are beneficial
- GELU or Swish for potentially better performance in some cases

## Related Concepts/Topics
- Activation function selection
- Task-specific design
- Binary vs multi-class classification
- Regression problems
- Vanishing gradient problem
- Loss function compatibility

## Estimated Time to Answer
8-10 minutes

## Reference
Sections 5.1.2.1, 5.1.2.2: Discussion of ReLU advantages and sigmoid for probability interpretation