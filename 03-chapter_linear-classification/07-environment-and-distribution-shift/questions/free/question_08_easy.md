# Question 8: Learning Problem Types

**Type:** Multiple Choice  
**Difficulty:** Easy  
**Learning Objective:** Distinguish between batch and online learning  
**Estimated Time:** 2 minutes

## Question

Which learning paradigm involves observing one sample at a time, making a prediction, and then receiving feedback before seeing the next sample?

A) Batch Learning  
B) Online Learning  
C) Reinforcement Learning  
D) Transfer Learning  

## Answer

**Correct Answer:** B) Online Learning

## Explanation

Online learning follows this sequential pattern:
1. Observe input x_t
2. Make prediction f_t(x_t) using current model
3. Receive true label y_t and feedback
4. Update model to f_{t+1}
5. Repeat with next sample

This contrasts with:
- **Batch Learning:** All training data available at once, model trained completely before deployment
- **Reinforcement Learning:** Agent takes actions in environment to maximize reward (broader framework)
- **Transfer Learning:** Using knowledge from one domain to help with another domain

Example: Stock price prediction where you predict tomorrow's price, observe actual price, then update model.

## Related Concepts
- Sequential Decision Making
- Streaming Data
- Adaptive Algorithms
- Real-time Learning