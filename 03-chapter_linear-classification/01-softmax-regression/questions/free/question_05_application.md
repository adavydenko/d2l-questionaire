# Question 5: Softmax Temperature Parameter

**Type:** Scenario-based Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of temperature scaling in softmax and its effects on probability distributions

## Question:
You are working on an image classification model that uses softmax regression. Your model outputs the following logits for three classes: [2.0, 1.0, 0.5]. You decide to apply temperature scaling with T=0.5 to make the model more confident. What will be the effect on the probability distribution?

A) The probabilities will become more uniform (closer to [0.33, 0.33, 0.33])  
B) The probabilities will become more peaked (the highest probability will increase further)  
C) The probabilities will remain exactly the same  
D) The temperature parameter only affects training, not inference  

## Correct Answer:
B) The probabilities will become more peaked (the highest probability will increase further)

## Detailed Explanation:
**Correct Answer (B):** Temperature scaling modifies the softmax function: σ(zᵢ/T) = exp(zᵢ/T) / Σⱼ exp(zⱼ/T)

When T < 1 (like T=0.5):
- The logits are divided by a value less than 1, effectively amplifying them
- This makes the differences between logits more pronounced
- The resulting probability distribution becomes more peaked (sharper)
- The highest probability increases and lower probabilities decrease

For the given logits [2.0, 1.0, 0.5] with T=0.5:
- Modified logits: [4.0, 2.0, 1.0]
- This creates a sharper probability distribution favoring the first class

**Incorrect Answers:**
- **A)** This would happen with T > 1, which smooths the distribution
- **C)** Temperature scaling always affects the distribution unless T = 1
- **D)** Temperature can be applied during both training and inference

## Related Concepts:
- Temperature scaling
- Model calibration
- Confidence vs accuracy
- Softmax function variations

**Estimated Time:** 4 minutes

**Reference:** Temperature scaling applications in softmax regression