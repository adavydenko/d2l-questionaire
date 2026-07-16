# Custom Layer - Question 0

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 0: Foundational (Easy)

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Identify the minimum interface required to implement a valid custom layer by subclassing nn.Module in PyTorch  
**Estimated Time:** 3 minutes  
**Related Concepts:** nn.Module, custom layers, forward method, __init__, object-oriented design

### Question Text:
A student wants to implement a custom layer in PyTorch by subclassing `nn.Module`. What is the minimum set of methods the student must define (beyond calling `super().__init__()`) for the layer to function correctly in a standard training loop?

**Answer Options:**  
A) Only `__init__()` — parameter registration is enough for the layer to be usable  
B) Only `forward()` — PyTorch infers initialization from the forward logic  
C) Both `__init__()` and `forward()` — `__init__()` sets up parameters/submodules and `forward()` defines the computation  
D) `__init__()`, `forward()`, and `backward()` — all three phases must be explicitly defined

**Correct Answer:** C

**Detailed Explanation:**
When subclassing `nn.Module`, two methods must be provided by the user:

1. **`__init__(self, ...)`** — called once at construction time. It must call `super().__init__()` to initialize the base class bookkeeping, and then register any learnable parameters (via `nn.Parameter`) and child submodules (via assignment or `nn.ModuleList`, etc.).

2. **`forward(self, x)`** — defines the computation performed on every call. PyTorch's `__call__` mechanism (inherited from `nn.Module`) invokes `forward()` and also runs registered hooks. This is where the mathematical transformation of the input tensor is specified.

**Why the other options are wrong:**

- **Option A**: Without `forward()`, calling the layer raises a `NotImplementedError` because `nn.Module.forward` is abstract. Having parameters alone is not sufficient.
- **Option B**: Without `__init__()` (or with a missing `super().__init__()` call), the internal `_parameters`, `_modules`, and `_buffers` dictionaries are never created, causing `AttributeError` at any parameter assignment. PyTorch cannot infer initialization from `forward()`.
- **Option D**: The `backward()` pass is handled automatically by PyTorch's autograd engine using the computational graph built during `forward()`. Users almost never override `backward()` for standard layers; doing so would bypass autograd and is only needed for custom gradient functions written with `torch.autograd.Function`.

---
