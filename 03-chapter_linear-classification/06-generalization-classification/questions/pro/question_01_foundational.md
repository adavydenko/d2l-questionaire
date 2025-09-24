# Question 1: Generalization vs Memorization

## Question Details
- **Question Number:** 1
- **Question Type:** Multiple Choice
- **Difficulty Level:** Easy
- **Category:** Foundational (30%)
- **Estimated Time:** 3 minutes

## Learning Objective
Test basic understanding of the fundamental difference between generalization and memorization in machine learning.

## Question Text
What is the primary difference between **generalization** and **memorization** in machine learning?

A) Generalization focuses on training accuracy while memorization focuses on test accuracy
B) Generalization learns general patterns that work on unseen data, while memorization learns specific input-output mappings from training data
C) Generalization requires more computational power than memorization
D) Generalization and memorization are essentially the same concept with different names

## Correct Answer
**B) Generalization learns general patterns that work on unseen data, while memorization learns specific input-output mappings from training data**

## Detailed Explanation

### Why B is Correct:
- **Generalization** refers to a model's ability to perform well on new, previously unseen data by learning underlying patterns and rules from the training data
- **Memorization** occurs when a model achieves high accuracy on training data by learning specific input-output mappings rather than general rules, leading to poor performance on new examples
- This distinction is fundamental to understanding why we care about test set performance rather than just training accuracy

### Why Other Options are Incorrect:
- **A)** Incorrect - Generalization actually focuses on performance on unseen data (test accuracy), not training accuracy
- **C)** Incorrect - Computational requirements are not the defining difference between these concepts
- **D)** Incorrect - These are fundamentally different approaches with very different outcomes for model performance

## Related Concepts
- Test set evaluation
- Overfitting
- Training vs validation vs test accuracy
- Model complexity

## Reference to Course Material
Chapter section on "Generalization" - the fundamental motivation for why we study generalization in machine learning.
