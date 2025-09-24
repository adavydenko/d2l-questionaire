# Question 1 - Foundational

**Difficulty Level:** Easy  
**Question Type:** Multiple Choice  
**Learning Objective:** Understand the basic Python function for exploring module contents  
**Estimated Time:** 2 minutes

## Question

Which Python built-in function is used to list all functions and classes available in a module?

A) `help()`  
B) `dir()`  
C) `list()`  
D) `inspect()`  

## Correct Answer
B) `dir()`

## Explanation

**Correct Answer (B):** The `dir()` function is the standard Python built-in function used to list all attributes (functions, classes, variables) available in a module or object. As shown in the material: `print(dir(torch.distributions))` lists all available functions and classes in PyTorch's distributions module.

**Incorrect Options:**
- **A) `help()`:** This function provides detailed documentation for a specific function or class, but doesn't list all available items in a module.
- **C) `list()`:** This is used to convert iterables to lists, not for exploring module contents.
- **D) `inspect()`:** While this module can be used for introspection, it's not the standard built-in function used for this basic task.

## Related Concepts
- Module exploration
- API documentation
- Python introspection
- Framework familiarization

## Real-world Application
This is fundamental for exploring any new Python library or framework, especially important when working with complex deep learning libraries like PyTorch or TensorFlow.