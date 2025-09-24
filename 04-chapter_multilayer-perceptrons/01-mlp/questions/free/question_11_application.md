# Question 11: Monotonicity and Activation Functions

**Question Type:** Problem-solving with Real-world Context  
**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of monotonicity constraints and when linear models fail

## Question

Consider the following real-world scenarios mentioned in the material:

**Scenario 1:** Predicting loan repayment probability based on applicant income
**Scenario 2:** Predicting health risk based on body temperature
**Scenario 3:** Classifying images of cats vs dogs based on pixel intensities

**Part A:** For each scenario, explain whether a monotonic relationship between input and output makes sense.

**Part B:** Identify which scenarios would be problematic for linear models and explain why.

**Part C:** For Scenario 2 (body temperature), design a simple feature engineering approach that could make a linear model more appropriate.

**Part D:** Explain how an MLP with activation functions could handle Scenario 2 without manual feature engineering.

## Expected Answer

**Part A - Monotonicity Analysis:**

**Scenario 1 (Loan Repayment vs Income):**
- **Monotonic relationship makes sense:** Higher income generally correlates with higher repayment probability
- **However:** The relationship is likely not linear (diminishing returns at high incomes)
- **Example:** $0→$50k increase has bigger impact than $1M→$1.05M increase

**Scenario 2 (Health Risk vs Body Temperature):**
- **Non-monotonic relationship:** Risk is lowest around 37°C (98.6°F)
- **Risk increases** as temperature moves away from normal in either direction
- **Too low (hypothermia)** and **too high (fever)** both indicate health problems

**Scenario 3 (Cat/Dog Classification vs Pixel Intensity):**
- **No clear monotonic relationship:** Individual pixel brightness has no consistent relationship to cat vs dog
- **Context dependency:** Same pixel intensity could indicate fur, background, lighting, etc.
- **Complex interactions:** Classification depends on patterns across many pixels

**Part B - Linear Model Problems:**

**Scenario 1:** Somewhat problematic
- Linear model could work but would miss the diminishing returns effect
- Might overestimate impact of very high incomes

**Scenario 2:** Highly problematic
- Linear model assumes monotonic relationship
- Cannot capture the U-shaped risk curve
- Would incorrectly predict lower risk for very low temperatures

**Scenario 3:** Completely problematic
- Linear model assumes simple weighted combination of pixel values
- Cannot capture spatial relationships or patterns
- Fails to understand context-dependent meaning of pixels

**Part C - Feature Engineering for Temperature:**

**Approach:** Transform temperature to distance from normal

```python
def engineer_temperature_feature(temp_celsius):
    normal_temp = 37.0
    return abs(temp_celsius - normal_temp)
```

**Rationale:**
- Distance from 37°C is monotonically related to health risk
- Both hypothermia (35°C) and fever (40°C) give distance = 3°C
- Linear model can now learn: risk = β₀ + β₁ × |temp - 37|

**Alternative features:**
- Squared deviation: (temp - 37)²
- Piecewise features: separate terms for too hot/too cold
- Categorical bins: normal, mild fever, high fever, hypothermia

**Part D - MLP Solution:**

An MLP with hidden layers and activation functions can automatically learn the non-monotonic relationship:

**Network Architecture:**
```
Temperature input → Hidden Layer(s) with ReLU → Output (risk probability)
```

**How it works:**
1. **First hidden layer** could learn to detect deviations from normal temperature
2. **Different neurons** could activate for "too hot" vs "too cold" conditions  
3. **Subsequent layers** could combine these signals to predict risk
4. **No manual feature engineering** required - network learns optimal representation

**Example learned features:**
- Neuron 1: ReLU(temp - 38) → detects fever
- Neuron 2: ReLU(36 - temp) → detects hypothermia  
- Output layer: combines both signals to predict risk

**Advantages:**
- Automatically discovers optimal features
- Can handle more complex temperature-risk relationships
- Generalizes to patterns not explicitly programmed

## Related Concepts/Topics
- Monotonicity in machine learning
- Feature engineering
- Linear model limitations
- Non-linear relationships
- Automatic feature learning
- Real-world ML applications

## Estimated Time to Answer
15-18 minutes

## Reference
Section 5.1.1.1: Examples of monotonicity violations including body temperature and its relationship to health