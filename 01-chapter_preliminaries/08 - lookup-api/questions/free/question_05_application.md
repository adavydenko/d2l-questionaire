# Question 5 - Application

**Difficulty Level:** Medium  
**Question Type:** Scenario-based Short Answer  
**Learning Objective:** Apply API exploration techniques to practical situations  
**Estimated Time:** 5 minutes

## Question

You are working on a new deep learning project and need to explore PyTorch's optimization modules. You want to:
1. See all available optimizers in `torch.optim`
2. Get detailed information about the Adam optimizer
3. Find out what parameters the SGD optimizer accepts

Write the three Python commands you would use to accomplish these tasks.

## Correct Answer

1. `dir(torch.optim)` or `print(dir(torch.optim))`
2. `help(torch.optim.Adam)`
3. `help(torch.optim.SGD)`

## Explanation

**Task 1:** `dir(torch.optim)` lists all functions, classes, and attributes in the torch.optim module, which would show available optimizers like Adam, SGD, RMSprop, etc.

**Task 2:** `help(torch.optim.Adam)` provides comprehensive documentation for the Adam optimizer, including its purpose, parameters, methods, and usage examples.

**Task 3:** `help(torch.optim.SGD)` shows detailed information about SGD including all its parameters (learning_rate, momentum, weight_decay, etc.).

## Alternative Acceptable Answers
- In Jupyter: `torch.optim?`, `torch.optim.Adam?`, `torch.optim.SGD?`
- For source code: `torch.optim.Adam??`, `torch.optim.SGD??`

## Related Concepts
- Optimization algorithms in deep learning
- Hyperparameter exploration
- Framework documentation
- Systematic API exploration

## Real-world Application
This workflow is essential when starting with any new library or when you need to understand the exact parameters and behavior of functions you're using in your models.