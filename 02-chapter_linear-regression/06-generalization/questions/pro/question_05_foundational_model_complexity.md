# Question 5: Foundational - Model Complexity Factors

## Question Details
- **Question Number:** 5
- **Type:** Multiple Select (Choose all that apply)
- **Difficulty Level:** Easy
- **Estimated Time:** 3 minutes

## Learning Objective
Test knowledge of the factors that determine model complexity in machine learning.

## Question Text
Which of the following are primary factors that determine **model complexity** in machine learning? (Choose all that apply)

A) The number of parameters in the model
B) The range of values that parameters can take
C) The size of the training dataset
D) The degree of polynomial features (for polynomial models)
E) The computational time required for training
F) The number of training epochs

## Correct Answer
A, B, and D are correct.

## Detailed Explanation
**Correct Factors (A, B, D):**

**A) Number of parameters:** 
- More parameters generally mean higher model complexity
- More parameters allow the model to fit more intricate patterns
- Example: A neural network with more weights and biases

**B) Range of values parameters can take:**
- Constraining parameter values (e.g., through regularization) reduces effective complexity
- Weight decay is mentioned as a regularization technique that limits parameter ranges
- Even with many parameters, constraints can control complexity

**D) Degree of polynomial features:**
- Higher-degree polynomials are more complex
- Example from chapter: polynomial of degree 'd' with formula ŷ = Σᵢ₌₀ᵈ xⁱwᵢ
- Higher degree allows fitting more complex curves

**Incorrect Options:**

**C) Size of training dataset:** This affects the **generalization gap**, not model complexity itself. More data helps complex models generalize better.

**E) Computational time:** This is a practical consideration but doesn't define model complexity in the theoretical sense.

**F) Number of training epochs:** This affects optimization and potential overfitting but doesn't change the model's inherent complexity.

## Related Concepts
- Model capacity and expressiveness
- Regularization techniques (weight decay)
- Polynomial curve fitting example
- Generalization gap relationship

## Reference to Source Material
From d2l.ai Chapter: "Model complexity depends on number of parameters and range of values parameters can take."