# Question 10 - Medium

## Question Type
Problem Solving

## Difficulty Level
Medium

## Learning Objective
Apply label shift correction using confusion matrix

## Question
You have a 3-class classification problem with confusion matrix C = [[0.8, 0.1, 0.1], [0.1, 0.9, 0.0], [0.2, 0.1, 0.7]] and observed predictions μ(ŷ) = [0.4, 0.3, 0.3] on the target domain. Calculate the estimated true label distribution p(y) in the target domain.

## Answer Options
N/A

## Correct Answer
p(y) = [0.25, 0.39, 0.36]. Calculated by solving Cp(y) = μ(ŷ), so p(y) = C^(-1)μ(ŷ). The inverse of C is approximately [[1.47, 0.21, 0.21], [0.16, 1.23, 0.07], [0.47, 0.32, 1.64]], giving p(y) = [0.25, 0.39, 0.36].

## Detailed Explanation
Label shift correction requires solving the linear system Cp(y) = μ(ŷ) where C is the confusion matrix, p(y) is the unknown true label distribution, and μ(ŷ) is the observed prediction distribution. We need to compute p(y) = C^(-1)μ(ŷ). After matrix inversion and multiplication, we get the corrected label distribution [0.25, 0.39, 0.36], which differs significantly from the observed predictions, indicating substantial label shift. This correction allows us to reweight training examples according to the true target class frequencies.

## Estimated Time
12 minutes

## Related Concepts
Linear Systems, Matrix Inversion, Class Rebalancing

---
*Generated for Deep Learning Course - Environment and Distribution Shift*  
*Author: MiniMax Agent*  
*Date: 2025-09-19*
