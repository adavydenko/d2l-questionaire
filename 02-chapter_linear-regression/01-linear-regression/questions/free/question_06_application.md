# Question 6: Application - Minibatch Selection

**Difficulty Level:** Medium  
**Question Type:** Ranking Exercise  
**Learning Objective:** Test understanding of minibatch size selection in practice  
**Estimated Time:** 4 minutes

## Question

You are training a linear regression model on a dataset with 10,000 examples using a modern GPU. Each example has 50 features. Assume the full dataset does **not** fit in GPU memory at once, training speed (wall-clock time per epoch) is your primary concern, and you will run many epochs until convergence. You need to choose an appropriate minibatch size for minibatch stochastic gradient descent. Consider the following options:

A) Minibatch size = 1 (pure SGD)  
B) Minibatch size = 50  
C) Minibatch size = 128  
D) Minibatch size = 10,000 (full batch gradient descent)

Rank these options from most to least appropriate **for this GPU training scenario**, explaining your reasoning for each choice.

## Correct Answer
Ranking: C > B > A > D

## Explanation

**Best Choice - C) Minibatch size = 128:**
- Falls within the recommended range of 32-256
- Is a power of 2, which optimizes computational efficiency
- Provides good balance between statistical properties and computational speed
- Enables effective vectorization

**Second Choice - B) Minibatch size = 50:**
- Within reasonable range but not optimal
- Not a power of 2, potentially less computationally efficient
- Still provides reasonable balance

**Third Choice - A) Minibatch size = 1 (SGD):**
- Very noisy gradient estimates require many more updates to converge
- Processes examples one-by-one, almost entirely eliminating GPU parallelism
- Extremely high kernel-launch overhead relative to useful computation
- Wall-clock time per epoch is far worse than any minibatch alternative on GPU hardware

**Worst Choice - D) Minibatch size = 10,000 (full batch gradient descent):**
- Exceeds available GPU memory in this scenario, requiring slow host-to-device transfers or CPU fallback
- Produces only one parameter update per epoch, dramatically slowing convergence in wall-clock time
- Note: on a convex problem like linear regression there are no local minima concerns - full batch is slow here purely due to memory pressure and infrequent updates, not optimization landscape issues

## Related Concepts
- Bias-variance tradeoff in gradient estimation
- Computational efficiency
- Memory constraints

## Reference
D2L Chapter: Linear Regression - Minibatch stochastic gradient descent