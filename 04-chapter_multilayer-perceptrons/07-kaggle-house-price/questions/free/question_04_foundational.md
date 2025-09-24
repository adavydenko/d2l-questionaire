# Question 4: Foundational - Error Measurement

## Difficulty Level: Easy

## Learning Objective
Test understanding of the evaluation metric used in regression problems and why logarithmic scaling is important.

## Question
Why does the Kaggle house price competition use root-mean-squared-error on the logarithm of prices rather than on the raw price values?

**True/False Questions:**
1. T/F: Logarithmic error measurement helps focus on relative rather than absolute errors
2. T/F: A $100,000 error should be weighted equally regardless of whether the house costs $125,000 or $4,000,000
3. T/F: The log-scale error formula used is: √(1/n ∑(log yi - log ŷi)²)
4. T/F: Small δ in |log y - log ŷ| ≤ δ translates to e^(-δ) ≤ ŷ/y ≤ e^δ

## Correct Answers
1. True
2. False
3. True
4. True

## Detailed Explanation

**1. True:** The chapter emphasizes "we care about relative quantities more than absolute quantities" and "we tend to care more about the relative error y-ŷ/y than about the absolute error y-ŷ."

**2. False:** The chapter provides a clear example: a $100,000 error when estimating a $125,000 house in rural Ohio is "probably doing a horrible job," but the same error on a $4+ million house in Los Altos Hills, California "might represent a stunningly accurate prediction."

**3. True:** The exact formula given in the chapter is: √(1/n ∑(log yi - log ŷi)²)

**4. True:** This mathematical relationship is explicitly stated in the chapter as the justification for using logarithmic error measurement.

**Key Insight:** Logarithmic scaling makes the error metric focus on **proportional accuracy** rather than absolute accuracy, which is more meaningful for prices that span multiple orders of magnitude.

## Estimated Time to Answer
4-5 minutes

## Related Concepts/Topics
- Evaluation metrics for regression
- Relative vs absolute error
- Logarithmic transformations
- Competition-specific metrics