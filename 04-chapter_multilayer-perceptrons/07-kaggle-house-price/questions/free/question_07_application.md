# Question 7: Application - Model Ensemble Strategy

## Difficulty Level: Medium

## Learning Objective
Test understanding of ensemble methods and how to combine predictions from multiple models trained via cross-validation.

## Question
In the chapter, predictions from K-fold cross-validation are combined using ensemble averaging. Analyze the following ensemble scenarios:

**Scenario:** You trained 5 models using 5-fold cross-validation. Each model outputs log-scale predictions for a test house. The log predictions are:
- Model 1: 12.1
- Model 2: 12.3  
- Model 3: 11.9
- Model 4: 12.2
- Model 5: 12.0

**Part A (3 points):** What is the final predicted house price using the ensemble averaging method shown in the chapter?

**Part B (4 points):** Compare this ensemble approach with the following alternatives:
1. Taking the median instead of mean of log predictions
2. Taking the geometric mean of raw price predictions
3. Weighted averaging based on validation performance

Which approach would you expect to be most robust and why?

**Part C (3 points):** If one model's validation loss was significantly worse (0.25) compared to others (0.15-0.17), how would you modify the ensemble?

## Correct Answers

**Part A:** $179,872

**Calculation steps:**
1. Average log prediction: (12.1 + 12.3 + 11.9 + 12.2 + 12.0) ÷ 5 = 12.1
2. Convert back to price scale: e^12.1 ≈ $179,872

**Part B:** **Weighted averaging (#3) would be most robust**

**Comparison:**
1. **Median of log predictions:** More robust to outliers than mean, but doesn't utilize all model information
2. **Geometric mean of raw prices:** Mathematically equivalent to averaging log predictions, same result as current method
3. **Weighted averaging:** Most robust - down-weights poorly performing models while maintaining all information

**Reasoning for weighted averaging:**
- Incorporates model quality information (validation performance)
- Reduces impact of overfitted or poorly generalized models
- Still uses all models but proportionally to their reliability
- Common practice in competition settings

**Part C:** Use inverse-variance weighting

**Implementation:**
- Weights = 1/validation_loss for each model
- Poor model (loss=0.25): weight = 1/0.25 = 4.0
- Good models (loss≈0.16): weight = 1/0.16 ≈ 6.25
- Normalize weights to sum to 1
- **Alternative:** Exclude the poor model entirely if performance gap is too large

## Detailed Explanation

The chapter shows: `ensemble_preds = torch.exp(torch.cat(preds, 1)).mean(1)` which:
1. Concatenates log-scale predictions from all models
2. Takes the mean across models (averaging in log space)
3. Applies exponential to convert back to price scale

**Mathematical equivalence:** Averaging log predictions then exponentiating is equivalent to taking the geometric mean of raw predictions.

**Practical considerations:** Equal weighting assumes all models perform similarly, but cross-validation provides performance metrics that can inform better weighting strategies.

## Estimated Time to Answer
10-12 minutes

## Related Concepts/Topics
- Ensemble methods
- Model averaging strategies
- Log-scale arithmetic
- Cross-validation for model selection
- Weighted ensemble techniques