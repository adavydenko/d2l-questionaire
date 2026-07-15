# Question 6: Softmax Probability Calculations

## Question Details
- **Question Number**: 6
- **Question Type**: Short Answer (Calculation)
- **Difficulty Level**: Medium
- **Learning Objective**: Students can manually calculate softmax probabilities from given logits and interpret the results.
- **Estimated Time**: 5 minutes
- **Related Concepts**: Softmax function, probability calculation, logits, exponential function

## Question Text

A 3-class classification model produces the following **raw outputs (logits)** for a single input:

**o = [2.0, 1.0, 0.0]**

**Indexing convention**: Classes are numbered 1, 2, 3 from left to right, matching the positions in the logit vector (so o₁ = 2.0, o₂ = 1.0, o₃ = 0.0).

**Part A**: Calculate the softmax probabilities for each class. Show your work and round to 3 decimal places.

**Part B**: Which class would the model predict for this input? Explain your reasoning.

**Part C**: If the true label for this input is **class 2** (i.e., the class corresponding to o₂ = 1.0, the second position in the logit vector), what is the cross-entropy loss for this prediction?

## Correct Answer

### Part A: Softmax Calculations

**Step 1: Calculate exponentials**
- exp(o₁) = exp(2.0) = 7.389
- exp(o₂) = exp(1.0) = 2.718  
- exp(o₃) = exp(0.0) = 1.000

**Step 2: Calculate denominator (normalization factor)**
- Σ exp(oᵢ) = 7.389 + 2.718 + 1.000 = 11.107

**Step 3: Calculate softmax probabilities**
- ŷ₁ = exp(o₁) / Σ exp(oᵢ) = 7.389 / 11.107 = **0.665**
- ŷ₂ = exp(o₂) / Σ exp(oᵢ) = 2.718 / 11.107 = **0.245**
- ŷ₃ = exp(o₃) / Σ exp(oᵢ) = 1.000 / 11.107 = **0.090**

**Verification**: 0.665 + 0.245 + 0.090 = 1.000 ✓

### Part B: Model Prediction

**Predicted class**: **Class 1** (first class)

**Reasoning**:
- ŷ₁ = 0.665 is the **highest probability**
- Model prediction = argmax(ŷ) = argmax([0.665, 0.245, 0.090]) = **class 1**
- This corresponds to the **highest logit** (o₁ = 2.0)
- Softmax **preserves ordering**: argmax(ŷ) = argmax(o)

### Part C: Cross-Entropy Loss

**Given**: True label is class 2, so y = [0, 1, 0] (one-hot encoded)

**Cross-entropy loss formula**: l(y, ŷ) = -Σᵢ yᵢ log(ŷᵢ)

**Calculation**:
- l = -(y₁ log(ŷ₁) + y₂ log(ŷ₂) + y₃ log(ŷ₃))
- l = -(0 × log(0.665) + 1 × log(0.245) + 0 × log(0.090))
- l = -log(0.245)
- l = -(-1.405) = **1.405**

## Detailed Explanation

### Understanding the Calculation Process

#### Step-by-Step Softmax Computation

**Mathematical foundation**: ŷᵢ = exp(oᵢ) / Σⱼ exp(oⱼ)

1. **Exponentiation**: Convert logits to positive values
   - This ensures all outputs are positive
   - Maintains relative ordering from logits

2. **Normalization**: Divide by sum to ensure probabilities
   - Forces outputs to sum to 1
   - Creates valid probability distribution

3. **Interpretation**: Higher logits → higher probabilities
   - Logit difference of 1.0 → probability ratio of e ≈ 2.718
   - Softmax "sharpens" the distribution compared to uniform

#### Numerical Example Analysis

**Logit differences**:
- o₁ - o₂ = 2.0 - 1.0 = 1.0
- o₁ - o₃ = 2.0 - 0.0 = 2.0
- o₂ - o₃ = 1.0 - 0.0 = 1.0

**Probability ratios**:
- ŷ₁/ŷ₂ = 0.665/0.245 = 2.714 ≈ e¹ ✓
- ŷ₁/ŷ₃ = 0.665/0.090 = 7.389 ≈ e² ✓
- ŷ₂/ŷ₃ = 0.245/0.090 = 2.722 ≈ e¹ ✓

### Cross-Entropy Loss Interpretation

#### Loss Value Analysis
**l = 1.405** indicates:

1. **Model confidence**: ŷ₂ = 0.245 (24.5% confidence in correct class)
2. **Prediction quality**: Model is somewhat uncertain but not completely wrong
3. **Comparison benchmarks**:
   - **Perfect prediction**: l = 0 (if ŷ₂ = 1.0)
   - **Uniform prediction**: l = -log(1/3) ≈ 1.099 (if all probabilities = 1/3)
   - **Wrong but confident**: l → ∞ (if ŷ₂ → 0)

#### Loss Behavior
- **Current loss (1.405) > uniform loss (1.099)**: Model performs worse than random
- **Loss increases** as model becomes more confident in wrong prediction
- **Loss decreases** as model assigns higher probability to correct class

### Practical Implications

#### Model Training
- **Gradient signal**: ∂l/∂o₂ = ŷ₂ - y₂ = 0.245 - 1 = -0.755
- **Update direction**: Increase o₂ (make model more confident in class 2)
- **Learning signal**: Magnitude of gradient indicates confidence level

#### Computational Considerations
- **Numerical stability**: For large logits, subtract max before computing softmax
- **Vectorization**: Can compute entire batch simultaneously
- **Memory efficiency**: Only store probabilities, not intermediate exponentials

### Real-World Context

This type of calculation appears in:

1. **Model evaluation**: Understanding prediction confidence
2. **Loss monitoring**: Tracking training progress
3. **Debugging**: Identifying model calibration issues
4. **Ensemble methods**: Combining predictions from multiple models

### Alternative Calculation Methods

**Using logarithm properties**:
- log(ŷᵢ) = oᵢ - log(Σⱼ exp(oⱼ))
- Avoids computing probabilities explicitly for loss calculation
- More numerically stable for extreme logit values

**Temperature scaling**:
- Modified softmax: ŷᵢ = exp(oᵢ/T) / Σⱼ exp(oⱼ/T)
- T > 1: "Softer" probabilities (less confident)
- T < 1: "Sharper" probabilities (more confident)

**Reference**: This calculation directly applies the mathematical formulations presented in the chapter's "Softmax Function" and "Cross-Entropy Loss" sections.