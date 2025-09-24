# Question 2: Foundational - True/False

## **Difficulty Level:** Easy
## **Learning Objective:** Test understanding of naming conventions in Python modules
## **Topic:** Module Function Naming Conventions

## **Question:**
True or False: When using `dir()` to explore a module, functions that start and end with double underscores `__` (like `__init__`) are typically internal Python special objects that can be ignored for general API exploration.

## **Correct Answer:** True

## **Explanation:**
**True:** Functions starting and ending with double underscores (`__`) are special Python objects (also called "dunder" methods) that implement built-in behaviors. While important for understanding how Python works internally, they are generally not the primary functions users need when exploring a deep learning API for practical usage. Similarly, functions starting with a single underscore `_` are internal functions that are typically not part of the public API.

## **Reference:** Chapter 2.7 Documentation - "Discovering Module Contents"

## **Estimated Time to Answer:** 2 minutes

## **Related Concepts:**
- Python naming conventions
- API exploration best practices
- Public vs private functions
- Module introspection