# Question 1: Foundational - Derivative Definition

**Question Number:** 1  
**Question Type:** Foundational  
**Difficulty Level:** Easy  
**Learning Objective:** Students will demonstrate understanding of the fundamental definition of a derivative

## Question Text

Which of the following represents the correct mathematical definition of a derivative for a scalar function $f(x)$?

**A)** ${f}^{\prime }\left(x\right)=\frac{f\left(x+h\right)-f\left(x\right)}{h}$ for any h > 0

**B)** ${f}^{\prime }\left(x\right)=\underset{h\to 0}{\lim}\frac{f\left(x+h\right)-f\left(x\right)}{h}$

**C)** ${f}^{\prime }\left(x\right)=\frac{f\left(x\right)-f\left(x-h\right)}{h}$ where h approaches 0

**D)** ${f}^{\prime }\left(x\right)=f\left(x+1\right)-f\left(x\right)$

## Correct Answer
**B)** ${f}^{\prime }\left(x\right)=\underset{h\to 0}{\lim}\frac{f\left(x+h\right)-f\left(x\right)}{h}$

## Detailed Explanation

**Correct Answer (B):** This is the precise mathematical definition of a derivative as presented in the d2l.ai material. The derivative represents the instantaneous rate of change of a function, which is found by taking the limit as h approaches 0 of the difference quotient. The limit is crucial because it ensures we're measuring the instantaneous rate rather than an average rate over a finite interval.

**Why Other Options Are Incorrect:**
- **Option A:** Missing the limit operation. Without taking the limit as h→0, this only gives an approximate rate of change over a finite interval h, not the instantaneous rate.
- **Option C:** While this represents a valid form of the difference quotient (backward difference), it's missing the limit notation and isn't the standard forward difference form presented in the material.
- **Option D:** This represents a simple difference with h=1, completely missing both the limit concept and the proper scaling by h.

**Deep Learning Connection:** In optimization, derivatives tell us "how rapidly a loss function would increase or decrease with infinitesimal changes in parameters," making this definition fundamental to gradient-based optimization algorithms.

## Estimated Time to Answer
2-3 minutes

## Related Concepts/Topics
- Rate of change
- Limits
- Instantaneous vs. average rate
- Optimization in deep learning
- Gradient descent foundations
- Notational conventions: ${f}^{\prime }\left(x\right)={y}^{\prime }=\frac{dy}{dx}=\frac{df}{dx}$