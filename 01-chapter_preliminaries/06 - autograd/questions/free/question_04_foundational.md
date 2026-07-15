# Question 4: Foundational - Autograd Design

**Difficulty Level:** Easy  
**Learning Objective:** Test basic knowledge of how automatic differentiation is implemented in dynamic vs. static computational graphs  
**Question Type:** Multiple Choice  
**Estimated Time:** 2 minutes  

## Question:
PyTorch builds the computational graph dynamically as operations execute (define-by-run), whereas older symbolic frameworks (e.g., early TensorFlow 1.x) required the graph to be fully defined before any values were computed (define-then-run). Which of the following is a direct consequence of PyTorch's dynamic graph approach for automatic differentiation?

A) Gradients can only be computed for scalar outputs, not vector or matrix outputs.  
B) The graph is rebuilt on every forward pass, so control flow (loops, conditionals) in Python naturally affects which gradients are computed.  
C) PyTorch must convert Python code into a static graph before it can call `.backward()`.  
D) Dynamic graphs eliminate the need to zero gradients between training iterations.  

## Correct Answer:
B) The graph is rebuilt on every forward pass, so control flow (loops, conditionals) in Python naturally affects which gradients are computed.

## Detailed Explanation:
**Correct Answer (B):** In a define-by-run system, the computational graph is constructed incrementally as each operation executes. This means an `if` statement or a `for` loop in user code changes the actual graph that gets differentiated, making it straightforward to differentiate through data-dependent control flow without any special symbolic constructs.

**Why other options are incorrect:**
- A) PyTorch supports vector Jacobian products via `.backward(gradient=...)` and `torch.autograd.jacobian`, so gradients are not limited to scalar outputs.
- C) This describes the define-then-run (static graph) approach, which is the opposite of PyTorch's dynamic design. PyTorch calls `.backward()` on the graph that was already built during the forward pass.
- D) Accumulated gradients are a property of how PyTorch stores `.grad` tensors (it adds to them rather than replacing them), not a property of dynamic vs. static graphs. Zeroing with `.zero_grad()` is still required.

**Key distinction:**
- **Dynamic graph (define-by-run):** graph is traced at runtime, each call can produce a different graph, Python control flow works natively.
- **Static graph (define-then-run):** graph is compiled once, control flow must be expressed in the graph language (e.g., `tf.cond`), enabling ahead-of-time optimization but reducing flexibility.

## Related Concepts/Topics:
- Dynamic vs. static computational graphs
- Reverse-mode automatic differentiation
- Control flow and autograd
- Gradient accumulation

## Reference:
Goodfellow et al., *Deep Learning*, Chapter 6 (backpropagation); d2l.ai autograd chapter (define-by-run semantics).