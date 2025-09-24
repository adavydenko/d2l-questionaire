# Question 6: Loss Function Analysis

**Type:** Short Answer  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to analyze cross-entropy loss behavior in different scenarios

## Question:
Consider a 3-class classification problem where the true label is class 1 (one-hot encoded as [1, 0, 0]). Calculate and explain the cross-entropy loss for the following two prediction scenarios:

**Scenario A:** Model predictions = [0.7, 0.2, 0.1]  
**Scenario B:** Model predictions = [0.4, 0.3, 0.3]  

Which scenario has higher loss and why? What does this tell us about model confidence and accuracy?

## Correct Answer:
**Scenario A Loss:** L = -[1×log(0.7) + 0×log(0.2) + 0×log(0.1)] = -log(0.7) ≈ 0.357

**Scenario B Loss:** L = -[1×log(0.4) + 0×log(0.3) + 0×log(0.3)] = -log(0.4) ≈ 0.916

**Scenario B has higher loss** because the model is less confident about the correct class (0.4 vs 0.7).

## Detailed Explanation:
**Mathematical Analysis:**
- In cross-entropy loss, only the probability assigned to the true class matters for the loss calculation
- Lower probability for the correct class → higher loss
- The loss function: L = -log(p_correct_class)

**Interpretation:**
- **Scenario A:** Model is confident (70%) and correct → lower loss
- **Scenario B:** Model is less confident (40%) about correct class → higher loss

**Key Insights:**
1. Cross-entropy heavily penalizes incorrect confident predictions
2. The loss encourages the model to assign high probability to the correct class
3. A confident wrong prediction would result in very high loss (approaching infinity as probability approaches 0)

## Related Concepts:
- Loss function behavior
- Model confidence vs accuracy
- Information theory foundations
- Gradient descent optimization

**Estimated Time:** 5 minutes

**Reference:** Cross-entropy loss properties and interpretation from d2l.ai Chapter 4.1