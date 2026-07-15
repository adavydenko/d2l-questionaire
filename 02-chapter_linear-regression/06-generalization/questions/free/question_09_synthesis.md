# Question 9: Mathematical Analysis of Generalization Gap

**Question Type:** Mathematical Problem  
**Difficulty Level:** Hard  
**Learning Objective:** Apply mathematical formulations to analyze generalization
**Estimated Time:** 10-12 minutes

## Question:
Consider a polynomial regression problem where you fit polynomials of different degrees to estimate a function. You have a dataset with n training examples.

**Given:**
- True function: $f^*(x) = 2x^2 + 0.5x + 1 + \epsilon$ where $\epsilon \sim \mathcal{N}(0, 0.1^2)$
- Training data: $n$ points sampled from $x \sim \text{Uniform}[-2, 2]$
- You fit polynomials: $\hat{f}_d(x) = \sum_{i=0}^{d} w_i x^i$ for degrees $d \in \{1, 2, 3, 5\}$

**Mathematical Tasks:**

1. **Bias Analysis:** Which polynomial degrees will have zero bias? Explain mathematically why.

2. **Variance Analysis:** Rank the polynomial degrees from lowest to highest expected variance. Justify using the relationship between model complexity and parameter count.

3. **Sample Complexity:** If you want the degree-5 polynomial to achieve similar generalization error to the degree-2 polynomial, approximately how much more training data would you need? Use the approximation that variance scales as $O(p/n)$ where $p$ is the number of parameters and $n$ is the number of training examples. Express your answer as a multiplicative factor (e.g., "about $k$ times more data") and show the calculation.

4. **Optimal Degree:** For small sample sizes ($n = 50$), predict which degree will have the lowest generalization error and explain your reasoning using bias-variance decomposition.

## Correct Answer:

### 1. Bias Analysis:

**Zero Bias Degrees:** $d \geq 2$ (degrees 2, 3, and 5)

**Mathematical Explanation:**
Bias measures how far the expected prediction is from the true function:
$$\text{Bias}^2 = (E[\hat{f}_d(x)] - f^*(x))^2$$

- **True function:** $f^*(x) = 2x^2 + 0.5x + 1$ (quadratic polynomial)
- **Degree 1:** Cannot represent $x^2$ term → **High bias**
- **Degree 2:** Can perfectly represent true function → **Zero bias**
- **Degree 3,5:** Can represent true function (extra terms have zero coefficients) → **Zero bias**

### 2. Variance Analysis:

**Ranking (Low → High Variance):** Degree 1 < Degree 2 < Degree 3 < Degree 5

**Mathematical Justification:**
Variance measures sensitivity to training data changes:
$$\text{Variance} = E[(\hat{f}_d(x) - E[\hat{f}_d(x)])^2]$$

**Parameter Count:**
- Degree 1: 2 parameters $(w_0, w_1)$
- Degree 2: 3 parameters $(w_0, w_1, w_2)$
- Degree 3: 4 parameters $(w_0, w_1, w_2, w_3)$
- Degree 5: 6 parameters $(w_0, w_1, w_2, w_3, w_4, w_5)$

**Principle:** More parameters → Higher sensitivity to training data → Higher variance

### 3. Sample Complexity Analysis:

**Answer:** Exactly 2 times more data needed

**Reasoning:**
Since both degree-2 and degree-5 polynomials have zero bias (they both include the true quadratic), achieving similar generalization error requires matching their variances.

Using the $O(p/n)$ scaling rule:
$$\text{Variance}_d \approx C \cdot \frac{p_d}{n_d}$$

Setting $\text{Variance}_{\text{degree-5}}(n_5) = \text{Variance}_{\text{degree-2}}(n_2)$:
$$\frac{p_5}{n_5} = \frac{p_2}{n_2}$$

$$n_5 = n_2 \cdot \frac{p_5}{p_2} = n_2 \cdot \frac{6}{3} = 2\,n_2$$

**Conclusion:** Under the $O(p/n)$ variance approximation, the degree-5 polynomial requires **twice as much training data** as the degree-2 polynomial to achieve the same generalization error.

### 4. Optimal Degree for n=50:

**Prediction:** Degree 2 will have lowest generalization error

**Bias-Variance Decomposition Analysis:**

$$\text{Generalization Error} = \text{Bias}^2 + \text{Variance} + \text{Noise}$$

**Degree 1:**
- Bias²: **High** (cannot fit quadratic)
- Variance: **Low** (2 parameters)
- **Total:** High due to bias

**Degree 2:**
- Bias²: **Zero** (perfect model class)
- Variance: **Moderate** (3 parameters, n=50 → ratio 1:17)
- **Total:** Optimal balance

**Degree 3:**
- Bias²: **Zero** 
- Variance: **Higher** (4 parameters, extra complexity)
- **Total:** Higher than degree 2

**Degree 5:**
- Bias²: **Zero**
- Variance: **Highest** (6 parameters, n=50 → ratio 1:8.3)
- **Total:** Likely overfitting

**Conclusion:** Degree 2 achieves the optimal bias-variance tradeoff for this sample size.

## Related Concepts:
- Bias-variance decomposition
- Model selection theory
- Sample complexity bounds
- Polynomial regression analysis
- Statistical learning theory