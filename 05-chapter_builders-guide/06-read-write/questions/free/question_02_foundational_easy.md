# Question 2: Foundational (Easy)

**Question Type:** True/False  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of what is actually saved when saving model parameters  
**Estimated Time:** 1.5 minutes

## Question:
True or False: When saving a deep learning model using the recommended `state_dict`-based approach (e.g., `torch.save(model.state_dict(), ...)` in PyTorch), both the model architecture and the learned parameters are saved together in a single file.

## Correct Answer:
False

## Detailed Explanation:
**False** - This is a crucial misconception to address. When using standard model saving functions in deep learning frameworks:

- **What IS saved:** Only the model *parameters* (weights and biases)
- **What is NOT saved:** The model architecture/structure itself

**Key Implication:** To restore a saved model, you must:
1. Define the model architecture in your code
2. Load the saved parameters into that architecture

**Example workflow:**
```python
# Save parameters only
torch.save(net.state_dict(), 'model.params')

# To restore: recreate architecture first, then load parameters
restored_net = MLP()  # Architecture must be defined
restored_net.load_state_dict(torch.load('model.params'))
```

## Related Concepts/Topics:
- Model state dictionary
- Model architecture vs parameters
- Model restoration process
- Framework-specific saving mechanisms

## Reference to Material:
From the chapter: "Only model *parameters* are saved, not the entire model architecture. To reinstate a model, its architecture must be generated in code, then parameters loaded from disk."