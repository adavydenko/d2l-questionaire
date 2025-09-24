# Question 3: Basic Data Separation

**Question Type:** True/False  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of input-target separation in supervised learning  
**Estimated Time:** 1.5 minutes  

## Question:
True or False: In supervised learning data preparation, it is common practice to separate the dataset into input features (predictors) and target values (what we want to predict).

## Correct Answer:
True

## Detailed Explanation:
**True** - This statement is correct. In supervised learning, we need to distinguish between:

1. **Input features (X):** The variables used to make predictions (e.g., NumRooms, RoofType)
2. **Target values (y):** The variable we want to predict (e.g., Price)

This separation is essential because:
- Machine learning models learn the relationship between inputs and targets
- We evaluate model performance by comparing predicted targets with actual targets
- The separation allows us to apply different preprocessing techniques to inputs vs. targets

**Reference to Material:** Section 2.2.2 demonstrates this with the code: `inputs, targets = data.iloc[:, 0:2], data.iloc[:, 2]`, where the first two columns become inputs and the third column (Price) becomes the target.

## Related Concepts/Topics:
- Supervised learning fundamentals
- Feature engineering
- Model training concepts
- Data preprocessing workflow