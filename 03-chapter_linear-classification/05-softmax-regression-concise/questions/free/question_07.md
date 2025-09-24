# Question 7

**Type:** Problem-solving Scenario  
**Difficulty Level:** Medium  
**Learning Objective:** Apply knowledge of model architecture choices and analyze their implications

## Question Text

A student implements a softmax regression model for classifying 1000 different objects from 224×224 RGB images. They notice that their model has approximately 150 million parameters. 

**Part A:** Calculate the expected number of parameters for this model.  
**Part B:** If the calculated number doesn't match their observation, what might explain the discrepancy?  
**Part C:** Suggest two ways to reduce the parameter count while maintaining the softmax regression approach.

## Correct Answer

**Part A: Expected Parameter Calculation**
- Input dimensions: 224 × 224 × 3 = 150,528 features (after flattening)
- Output classes: 1000
- Linear layer parameters: (150,528 × 1000) + 1000 = 150,529,000 parameters
- **Expected total: ~150.5 million parameters**

**Part B: Explaining the Discrepancy**
The student's observation (~150 million) closely matches the expected calculation, suggesting their implementation is correct. Minor differences could be due to:
- Framework overhead in parameter counting
- Additional parameters from optimizer state
- Rounding in reporting mechanisms

**Part C: Reducing Parameter Count**
1. **Input Preprocessing:** Resize images to smaller dimensions (e.g., 128×128 or 64×64)
   - 128×128×3 = 49,152 features → ~49.2M parameters
   - 64×64×3 = 12,288 features → ~12.3M parameters

2. **Feature Selection/PCA:** Apply dimensionality reduction before the linear layer
   - Use PCA to reduce 150,528 features to, e.g., 1000 principal components
   - Result: 1000 × 1000 + 1000 = 1,001,000 parameters

## Detailed Explanation

This problem tests practical understanding of:
- **Parameter counting in linear layers:** weights + biases
- **Impact of input dimensions on model size:** Linear scaling with input size
- **Trade-offs in model design:** Performance vs. computational efficiency

**Real-world relevance:** Understanding parameter counts is crucial for:
- Memory requirement estimation
- Training time prediction
- Model deployment considerations

## Estimated Time to Answer
6 minutes

## Related Concepts/Topics
- Linear layer parameter calculation
- Model complexity analysis
- Dimensionality reduction techniques
- Memory efficiency in deep learning