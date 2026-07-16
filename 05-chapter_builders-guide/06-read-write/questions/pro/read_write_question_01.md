# Read Write - Question 1

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Understand basic tensor saving and loading operations in PyTorch  
**Estimated Time:** 3 minutes  

**Question Text:**
Which PyTorch function is used to save a tensor to disk? Select exactly one option from the list below.

**Answer Options:**
A) `torch.save()`
B) `torch.dump()`
C) `torch.export()`
D) `torch.write()`

**Correct Answer:** A) `torch.save()`

**Detailed Explanation:**
`torch.save()` is the primary function in PyTorch for saving tensors, models, and other objects to disk. It uses Python's pickle protocol to serialize objects. The function can save individual tensors, model state dictionaries, entire models, or any other Python object. The saved files typically use the `.pt` or `.pth` extension by convention.

**Related Concepts:** tensor serialization, pickle protocol, file I/O, PyTorch basics

---

#
