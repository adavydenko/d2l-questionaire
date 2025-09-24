# Question 4: Application (Medium)

**Question Type:** Scenario-based Short Answer  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to apply tensor saving concepts to practical scenarios involving different data structures  
**Estimated Time:** 4 minutes

## Question:
You are working on a computer vision project where you need to save the following data for later analysis:
- A tensor `features` containing extracted image features
- A tensor `labels` containing corresponding class labels  
- A tensor `metadata` containing image timestamps

Describe two different approaches you could use to save this related data using PyTorch, and explain the advantages of each approach. Provide the specific code for both approaches.

## Expected Answer:

**Approach 1: Save as a List**
```python
data_list = [features, labels, metadata]
torch.save(data_list, 'vision_data_list.pt')

# Loading:
loaded_features, loaded_labels, loaded_metadata = torch.load('vision_data_list.pt')
```

**Approach 2: Save as a Dictionary**
```python
data_dict = {
    'features': features,
    'labels': labels, 
    'metadata': metadata
}
torch.save(data_dict, 'vision_data_dict.pt')

# Loading:
loaded_data = torch.load('vision_data_dict.pt')
loaded_features = loaded_data['features']
loaded_labels = loaded_data['labels']
loaded_metadata = loaded_data['metadata']
```

## Detailed Explanation:

**Advantages of List Approach:**
- Simpler syntax for saving
- Maintains order of tensors
- Efficient for small number of tensors
- Direct unpacking when loading

**Advantages of Dictionary Approach:**
- **Self-documenting**: Keys provide clear labels for each tensor
- **Flexible loading**: Can load specific tensors without loading all
- **Extensible**: Easy to add more tensors later
- **Readable**: Code is more maintainable and less error-prone

**Best Practice:** Dictionary approach is generally preferred for multiple related tensors as it provides better code clarity and maintainability.

## Related Concepts/Topics:
- Data organization strategies
- Python data structures in deep learning
- Code maintainability
- Tensor grouping patterns

## Reference to Material:
Builds on chapter examples: "torch.save([x,y], 'x-files')" and "mydict = {'x':x,'y':y}; torch.save(mydict, 'mydict')"