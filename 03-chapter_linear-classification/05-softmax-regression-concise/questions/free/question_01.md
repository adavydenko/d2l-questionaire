# Question 1

**Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Understand the purpose of the Flatten layer in softmax regression implementation

## Question Text

In the concise implementation of softmax regression, why is a `Flatten` layer typically used before the linear layer?

A) To increase the computational efficiency of the model  
B) To convert the multi-dimensional input tensor to a 2D tensor while preserving the batch dimension  
C) To apply regularization to prevent overfitting  
D) To normalize the input data to zero mean and unit variance  

## Correct Answer
B) To convert the multi-dimensional input tensor to a 2D tensor while preserving the batch dimension

## Detailed Explanation

**Correct Answer (B):** The Flatten layer is used to convert a fourth-order tensor (like image data with dimensions batch_size × channels × height × width) into a second-order tensor (batch_size × features) while keeping the batch dimension unchanged. This is necessary because the linear layer expects a 2D input where each sample is represented as a 1D feature vector.

**Why other options are incorrect:**
- A) While flattening may have computational implications, its primary purpose is tensor reshaping, not efficiency optimization
- C) Flattening is not a regularization technique; it's a preprocessing step for tensor compatibility
- D) Flattening doesn't perform any normalization; it only changes the tensor shape

**Reference to Material:** As stated in the chapter: "We use a Flatten layer to convert the fourth-order tensor X to second order by keeping the dimensionality along the first axis unchanged."

## Estimated Time to Answer
2 minutes

## Related Concepts/Topics
- Tensor operations and reshaping
- Neural network architecture design
- Data preprocessing for deep learning
- Linear layer input requirements