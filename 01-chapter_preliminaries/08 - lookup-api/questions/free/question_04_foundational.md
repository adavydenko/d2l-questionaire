# Question 4 - Foundational

**Difficulty Level:** Easy  
**Question Type:** Multiple Choice  
**Learning Objective:** Use Python's built-in tools to discover available functions in a module  
**Estimated Time:** 1 minute

## Question

You have just imported PyTorch with `import torch` and want to find out which functions and attributes are available inside `torch.nn`. Which Python built-in call gives you a complete list of all names defined in that module?

A) `help(torch.nn)`  
B) `dir(torch.nn)`  
C) `type(torch.nn)`  
D) `vars(torch.nn).__doc__`  

## Correct Answer
B) `dir(torch.nn)`

## Explanation

**Correct Answer (B):** `dir(obj)` returns a sorted list of all names (functions, classes, constants) defined in the given module or object. Running `dir(torch.nn)` is therefore the standard first step when exploring what a module exposes.

**Incorrect Options:**
- **A):** `help(torch.nn)` prints a human-readable docstring, which is useful for understanding how to use the module but does not return a programmatic list of names — it is the natural *second* step after `dir()`.
- **C):** `type(torch.nn)` returns the type of the object (e.g. `<class 'module'>`), not the names it contains.
- **D):** `vars(torch.nn).__doc__` is not a valid pattern for listing names; `vars()` returns the `__dict__` of an object, and appending `.__doc__` would raise an `AttributeError` on a plain `dict`.

## Related Concepts
- Python introspection with `dir()` and `help()`
- Module namespaces
- API discovery workflow

## Real-world Application
When working with an unfamiliar library, calling `dir()` on a module or object and then `help()` on a specific item is a fast, dependency-free way to explore the API without leaving the Python session.