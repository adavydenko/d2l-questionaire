# Question 6: SGD Weight Update with Decay

**Question Type**: Fill-in-the-blank  
**Difficulty Level**: Easy  
**Learning Objective**: Understand how weight decay modifies the SGD update rule

## Question Text

The standard SGD weight update rule is: w ← w - η∇L(w)

When L2 weight decay is applied, the update rule becomes:

w ← _______ × w - η∇L_original(w)

Fill in the blank with the correct expression.

A) (1 + ηλ)  
B) (1 - ηλ)  
C) (η - λ)  
D) (ηλ)  

## Correct Answer
**B) (1 - ηλ)**

## Answer Explanations

**Correct (B)**: The complete weight update rule with L2 weight decay is:
w ← (1 - ηλ)w - η∇L_original(w)

**Derivation**:
1. Start with regularized loss: L_total = L_original + (λ/2)‖w‖²
2. Take gradient: ∇L_total = ∇L_original + λw
3. Apply SGD: w ← w - η(∇L_original + λw)
4. Rearrange: w ← w - η∇L_original - ηλw
5. Factor: w ← (1 - ηλ)w - η∇L_original

**Why it's called "Weight Decay"**: The term (1 - ηλ) is less than 1 (assuming η and λ are positive), so at each step, the weights are multiplied by a factor less than 1, causing them to "decay" toward zero.

**Incorrect Options**:
- **A) (1 + ηλ)**: Would cause weights to grow, opposite of decay
- **C) (η - λ)**: Incorrect mathematical form
- **D) (ηλ)**: Missing the "1" term from the correct expression

## Practical Insight

If ηλ = 0.001, then weights are multiplied by 0.999 each step, creating a gradual decay effect.

## Estimated Time
3-4 minutes

## Related Concepts
- Stochastic Gradient Descent
- Gradient calculation
- Weight update rules
- Mathematical derivations
- Regularization mechanics