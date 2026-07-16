# Question 1 - Foundational

**Difficulty Level:** Easy  
**Question Type:** Multiple Choice  
**Learning Objective:** Use Python's built-in tools to read documentation for a specific function or class  
**Estimated Time:** 2 minutes

## Question

After running `dir(torch.distributions)` you spot a function called `torch.distributions.Bernoulli`. Which Python built-in call should you use next to read its usage documentation and parameter descriptions without leaving your Python session?

A) `list(torch.distributions.Bernoulli)`  
B) `type(torch.distributions.Bernoulli)`  
C) `help(torch.distributions.Bernoulli)`  
D) `dir(torch.distributions.Bernoulli)`  

## Correct Answer
C) `help(torch.distributions.Bernoulli)`

## Explanation

**Correct Answer (C):** `help(obj)` prints the docstring of the given function or class in a human-readable format, including a description of its parameters, return values, and example usage. It is the natural second step after using `dir()` to discover a name: first `dir()` to find what exists, then `help()` to understand how to use it.

**Incorrect Options:**
- **A) `list(...)`:** Calling `list()` on a class attempts to iterate over it, which will raise a `TypeError` for non-iterable objects. It does not show documentation.
- **B) `type(...)`:** Returns the Python type of the object (e.g., `<class 'type'>`), which tells you nothing about how to use the function or what its parameters are.
- **D) `dir(...)`:** `dir()` on the class would list the attributes and methods defined on `Bernoulli` itself — useful for deeper exploration, but not for reading the top-level usage documentation.

## Related Concepts
- API discovery workflow (`dir()` then `help()`)
- Docstrings and inline documentation
- Python introspection
- Framework familiarization

## Real-world Application
The two-step workflow — `dir()` to enumerate names, then `help()` to read documentation — is a fast, dependency-free way to explore any Python library without needing a browser or external docs site.