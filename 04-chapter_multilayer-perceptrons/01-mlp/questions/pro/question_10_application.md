# Question 10: Activation Function Selection

## Question Details
- **Question Number:** 10
- **Question Type:** Scenario-based Multiple Choice
- **Difficulty Level:** Medium (Application)
- **Learning Objective:** Apply knowledge of activation function properties to select appropriate functions for different scenarios
- **Estimated Time:** 5 minutes

## Question Text
You are building different neural networks for various applications. Match each scenario with the most appropriate activation function for the **output layer**:

**Scenarios:**
1. Binary classification (spam detection)
2. Multi-class classification (10 digit recognition)
3. Regression (predicting house prices)
4. Multi-label classification (image tagging with multiple objects)

**Activation Functions:**
A) Linear (no activation)
B) Sigmoid
C) Softmax
D) ReLU

**Your answers:** 1-__, 2-__, 3-__, 4-__

## Correct Answer
1. **B (Sigmoid)**
2. **C (Softmax)**
3. **A (Linear/no activation)**
4. **B (Sigmoid)**

## Detailed Explanation

**1. Binary classification → Sigmoid (B)**
- **Reason:** Sigmoid outputs range (0,1), perfect for probability of positive class
- **Interpretation:** Output represents P(positive class)
- **Loss function:** Binary cross-entropy pairs naturally with sigmoid
- **Example:** P(spam) = 0.8 means 80% probability the email is spam

**2. Multi-class classification → Softmax (C)**
- **Reason:** Softmax ensures outputs sum to 1, creating probability distribution
- **Interpretation:** Each output represents P(class_i)
- **Mutual exclusivity:** Perfect for scenarios where only one class can be true
- **Example:** P(digit=3) = 0.7, P(digit=5) = 0.2, P(digit=8) = 0.1

**3. Regression → Linear/no activation (A)**
- **Reason:** Regression requires unrestricted output range (-∞, ∞)
- **Interpretation:** Direct prediction of continuous values
- **Loss function:** Mean squared error works directly with linear outputs
- **Example:** House price = $425,000 (no bounds needed)

**4. Multi-label classification → Sigmoid (B)**
- **Reason:** Independent binary decisions for each label
- **Interpretation:** Each output represents P(label_i is present)
- **Independence:** Labels can co-occur (unlike multi-class)
- **Example:** Image contains: cat (0.9), dog (0.1), car (0.8), tree (0.6)

**Why other options are incorrect:**

**ReLU for output layers:**
- **Problem:** Range [0, ∞) doesn't match probability requirements
- **Limited use:** Occasionally used for regression when outputs must be positive

**Wrong activation choices:**
- Softmax for binary classification: Unnecessary complexity
- Sigmoid for regression: Restricts output to (0,1)
- Linear for classification: No probability interpretation

**Key decision factors:**
- **Output range requirements**
- **Probability interpretation needs**
- **Independence vs mutual exclusivity**
- **Loss function compatibility**

## Related Concepts
- Output layer design
- Classification vs regression
- Probability interpretation
- Multi-class vs multi-label
- Loss function selection

## References
Section 5.1.2 (Activation Functions), Section 5.1.3 (Summary and Discussion)