# Question 2 - Foundational

**Difficulty Level:** Easy  
**Question Type:** True/False  
**Learning Objective:** Identify internal/private Python functions and attributes  
**Estimated Time:** 1 minute

## Question

True or False: When exploring a module using `dir()`, functions that start and end with double underscores (`__`) should generally be ignored as they are special Python objects.

## Correct Answer
True

## Explanation

**Correct Answer:** True. The material explicitly states: "Generally, we can ignore functions that start and end with `__` (special objects in Python) or functions that start with a single `_` (usually internal functions)." 

Functions with double underscores are Python's "magic methods" or "dunder methods" (like `__init__`, `__str__`, `__len__`) that are used internally by Python for special operations. While they serve important purposes, they are typically not the primary interface that users interact with when using a library.

Single underscore prefixes (like `_private_function`) indicate internal or private functions that are meant for internal use by the library developers.

## Related Concepts
- Python naming conventions
- Magic methods/dunder methods
- Public vs private interfaces
- API design principles

## Real-world Application
Understanding this convention helps developers focus on the intended public API when exploring new libraries, making learning more efficient.