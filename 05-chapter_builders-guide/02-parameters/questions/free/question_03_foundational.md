# Question 3 - Foundational (Easy)

## **Question Type:** Fill-in-the-blank
## **Difficulty Level:** Easy
## **Learning Objective:** Test knowledge of parameter access methods across frameworks
## **Estimated Time:** 4 minutes

---

## **Question:**
Complete the following code snippets for accessing the actual numerical values of parameters in different deep learning frameworks:

1. **PyTorch:** To access the numerical value of a weight parameter:
   `net[2].weight.______`

2. **MXNet:** To access the numerical value of a bias parameter:
   `net[1].bias.______()`

3. **PyTorch:** To get all parameter names and shapes at once:
   `[(name, param.shape) for name, param in net.____________()]`

---

## **Correct Answers:**
1. **data**
2. **data**
3. **named_parameters**

## **Detailed Explanation:**

1. **PyTorch `.data`:** In PyTorch, parameter objects store the actual numerical values in the `.data` attribute. Example: `net[2].weight.data` returns the tensor containing the weight values.

2. **MXNet `.data()`:** In MXNet, you access the numerical values by calling the `.data()` method on the parameter object. Note the parentheses indicating it's a method call.

3. **PyTorch `.named_parameters()`:** This method returns an iterator over all parameters in the model, yielding tuples of (name, parameter) pairs. It's useful for accessing all parameters systematically.

**Reference to Material:** These specific syntax examples are demonstrated in the chapter's code examples across different frameworks.

---

## **Related Concepts:**
- Framework-specific parameter access syntax
- Parameter iteration methods
- Numerical value extraction from parameter objects
- Cross-framework compatibility considerations