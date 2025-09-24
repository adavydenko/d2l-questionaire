# Question 4: Multiclass vs Binary Classification

**Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of the difference between multiclass and binary classification in context of softmax

## Question:
What is the key difference between using softmax regression for multiclass classification versus logistic regression for binary classification?

A) Softmax uses multiple output neurons while logistic regression uses only one  
B) Softmax always requires more training data than logistic regression  
C) Softmax is computationally faster than logistic regression  
D) Softmax only works with categorical features while logistic regression works with numerical features  

## Correct Answer:
A) Softmax uses multiple output neurons while logistic regression uses only one

## Detailed Explanation:
**Correct Answer (A):** In softmax regression for multiclass classification, we have one output neuron for each class (e.g., 10 neurons for 10 classes), and the softmax function normalizes these outputs into a probability distribution. In contrast, binary logistic regression uses only one output neuron with a sigmoid activation, outputting the probability of one class (the other class probability is 1 - p).

**Incorrect Answers:**
- **B)** Data requirements depend on problem complexity, not the choice between softmax and logistic regression
- **C)** Computational speed depends on implementation and problem size; softmax is actually more computationally intensive due to multiple outputs
- **D)** Both can work with any type of features after proper preprocessing

## Related Concepts:
- Binary vs multiclass classification
- Sigmoid vs softmax activation
- Output layer architecture
- One-vs-all classification strategies

**Estimated Time:** 2.5 minutes

**Reference:** Comparison between softmax regression and logistic regression from d2l.ai Chapter 4.1