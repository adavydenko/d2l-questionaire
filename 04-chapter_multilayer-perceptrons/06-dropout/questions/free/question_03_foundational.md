# Question 3 - Foundational

## Question Details
- **Question Number:** 3
- **Question Type:** True/False
- **Difficulty Level:** Easy
- **Learning Objective:** Students understand the difference between training and inference behavior with dropout
- **Estimated Time:** 2 minutes
- **Related Topics:** Training vs Inference, Model Deployment

## Question Text
True or False: Dropout should be applied during both training and testing phases of a neural network.

## Answer
**Correct Answer:** False

## Detailed Explanation

**Why False:**
Dropout is typically disabled during testing/inference. The material clearly states: "Typically, we disable dropout at test time. Given a trained model and a new example, we do not drop out any nodes and thus do not need to normalize."

**Reasoning:**
1. **Training phase:** Dropout is active to provide regularization and prevent overfitting
2. **Testing phase:** Dropout is disabled to ensure deterministic and consistent predictions
3. **Scaling consideration:** During training, we scale by 1/(1-p) to maintain expected values. At test time, we use all neurons without scaling.

**Exception noted in the material:**
"However, there are some exceptions: some researchers use dropout at test time as a heuristic for estimating the uncertainty of neural network predictions: if the predictions agree across many different dropout outputs, then we might say that the network is more confident."

**Key implications:**
- Standard practice: Dropout OFF during inference
- Ensures reproducible predictions
- Uses the full capacity of the trained network
- Special research applications may use dropout for uncertainty estimation

**Related Concepts:**
- Model evaluation consistency
- Deterministic inference
- Uncertainty quantification (advanced topic)
