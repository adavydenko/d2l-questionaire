# Question 6: Application - Calculating Derivatives Using Rules

**Question Number:** 6  
**Question Type:** Application  
**Difficulty Level:** Medium  
**Learning Objective:** Students will apply differentiation rules to calculate derivatives of complex expressions

## Question Text

Using the differentiation rules, calculate the derivative of $f(x) = 3x^2 - 4x + 2e^x - \frac{5}{x}$ with respect to x.

Show your work by identifying which rule applies to each term.

## Correct Answer
$f'(x) = 6x - 4 + 2e^x + \frac{5}{x^2}$

## Detailed Explanation

**Step-by-Step Solution:**

We'll apply the differentiation rules from the d2l.ai material to each term:

$f(x) = 3x^2 - 4x + 2e^x - \frac{5}{x}$

Rewriting the last term: $f(x) = 3x^2 - 4x + 2e^x - 5x^{-1}$

**Term 1: $3x^2$**
- Apply: Constant multiple rule + Power rule
- $\frac{d}{dx}(3x^2) = 3 \cdot \frac{d}{dx}(x^2) = 3 \cdot 2x^{2-1} = 6x$

**Term 2: $-4x$**
- Apply: Constant multiple rule + Power rule
- $\frac{d}{dx}(-4x) = -4 \cdot \frac{d}{dx}(x^1) = -4 \cdot 1x^{1-1} = -4$

**Term 3: $2e^x$**
- Apply: Constant multiple rule + Exponential rule
- $\frac{d}{dx}(2e^x) = 2 \cdot \frac{d}{dx}(e^x) = 2 \cdot e^x = 2e^x$

**Term 4: $-5x^{-1}$**
- Apply: Constant multiple rule + Power rule
- $\frac{d}{dx}(-5x^{-1}) = -5 \cdot \frac{d}{dx}(x^{-1}) = -5 \cdot (-1)x^{-1-1} = 5x^{-2} = \frac{5}{x^2}$

**Final Result (Sum Rule):**
$f'(x) = 6x - 4 + 2e^x + \frac{5}{x^2}$

**Rules Applied:**
1. **Sum Rule:** Derivative of sum equals sum of derivatives
2. **Constant Multiple Rule:** $\frac{d}{dx}[Cf(x)] = C\frac{d}{dx}f(x)$
3. **Power Rule:** $\frac{d}{dx}x^n = nx^{n-1}$
4. **Exponential Rule:** $\frac{d}{dx}e^x = e^x$

**Deep Learning Connection:** This type of calculation is fundamental in:
- Computing gradients of complex loss functions
- Backpropagation through layers with different activation functions
- Regularization terms (L1, L2) that involve powers of parameters
- Exponential terms in softmax and cross-entropy calculations

## Estimated Time to Answer
4-5 minutes

## Related Concepts/Topics
- Differentiation rules application
- Loss function gradients
- Activation function derivatives
- Regularization term gradients
- Composite function analysis