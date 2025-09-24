# Read Write - Question 3

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** True/False  
**Difficulty Level:** Easy  
**Learning Objective:** Understand the difference between saving model architecture and parameters  
**Estimated Time:** 2 minutes  

**Question Text:**
True or False: When you save a PyTorch model using `torch.save(model, 'model.pt')`, both the model architecture and its trained parameters are saved together.

**Correct Answer:** True

**Detailed Explanation:**
When saving an entire model object using `torch.save(model, 'model.pt')`, PyTorch saves both the model's architecture (class definition, layer structure) and its parameters (weights and biases). However, this approach has limitations: the model class must be available when loading, and it's less flexible for cross-framework compatibility. The preferred approach is usually to save only the state dictionary using `torch.save(model.state_dict(), 'model.pt')` and reconstruct the model separately.

**Related Concepts:** model serialization, state dictionary, model architecture, parameter storage

---

## APPLICATION QUESTIONS (Medium)

#