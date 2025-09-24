# Question 1 - Foundational

## Question Details
- **Question Number:** 1
- **Question Type:** Multiple Choice
- **Difficulty Level:** Easy
- **Learning Objective:** Students can recall the basic definition and purpose of dropout in neural networks
- **Estimated Time:** 2 minutes
- **Related Topics:** Regularization, Overfitting Prevention, Neural Network Fundamentals

## Question Text
What is the primary purpose of dropout in neural networks?

A) To increase the number of parameters in the model
B) To prevent overfitting by randomly setting some neurons to zero during training
C) To speed up the training process by reducing computational complexity
D) To increase the learning rate during backpropagation

## Answer
**Correct Answer:** B) To prevent overfitting by randomly setting some neurons to zero during training

## Detailed Explanation

**Why B is correct:**
Dropout is a regularization technique designed to prevent overfitting. During training, dropout randomly sets a fraction of neurons (typically hidden layer activations) to zero with a certain probability p. This prevents the network from becoming overly dependent on specific neurons and forces it to learn more robust representations. As stated in the material: "dropout involves injecting noise while computing each internal layer during forward propagation, and it has become a standard technique for training neural networks."

**Why other options are incorrect:**
- **A) Incorrect:** Dropout actually reduces the effective number of active parameters during training by setting some to zero.
- **C) Incorrect:** While dropout may slightly reduce computation during training (fewer active neurons), this is not its primary purpose. The goal is regularization, not speed.
- **D) Incorrect:** Dropout does not directly affect the learning rate. It's a structural modification to the network, not an optimization parameter.

**Key Concepts:**
- Dropout is a regularization technique
- It randomly zeros out neurons during training
- The main goal is preventing overfitting
- It helps break co-adaptation between neurons
