# Foundational Question 6: Computational Graph Components

**Difficulty Level:** Easy  
**Learning Objective:** Students will identify the basic components of computational graphs  
**Format:** Fill-in-the-blank  
**Estimated Time:** 55 seconds

## Question

In a computational graph, _______ represent mathematical operations or functions, while _______ represent the flow of data between operations.

## Answer

**Correct Answer:** nodes (or vertices), edges

## Explanation

Computational graphs use standard graph theory terminology where nodes (vertices) represent computational operations like matrix multiplication, addition, or activation functions. Edges represent the flow of tensors/data from one operation to another. This structure allows automatic differentiation frameworks to track dependencies and compute gradients efficiently by traversing the graph in reverse order.

## Related Concepts

- Graph theory
- Mathematical operations
- Data dependencies
- Automatic differentiation