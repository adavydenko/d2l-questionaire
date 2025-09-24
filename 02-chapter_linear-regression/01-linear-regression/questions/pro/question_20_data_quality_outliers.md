# Question 20: Data Quality and Outlier Handling

**Question Type**: Problem-Solving Scenario  
**Difficulty Level**: Medium  
**Learning Objective**: Identify and handle data quality issues that affect linear regression performance  
**Estimated Time**: 7 minutes  
**Related Concepts**: Data Quality, Outlier Detection, Data Preprocessing, Robust Regression

## Question:

You're building a linear regression model to predict apartment rental prices. During exploratory data analysis, you discover several data quality issues:

**Dataset Overview:**
- 5,000 apartment listings
- Features: size (sq ft), bedrooms, bathrooms, age (years), distance_to_subway (miles)
- Target: monthly_rent ($)

**Identified Issues:**

**Issue 1 - Extreme Outliers:**
- 3 apartments with rent > $50,000/month (normal range: $800-$4,000)
- 2 apartments with size > 10,000 sq ft (normal range: 300-2,500 sq ft)
- 1 apartment with age = 200 years (normal range: 0-100 years)

**Issue 2 - Data Entry Errors:**
- 15 apartments with 0 bedrooms but size > 1,000 sq ft
- 8 apartments with bathrooms = 0 (likely missing data)
- 25 apartments with distance_to_subway = 0 (likely downtown area or data entry error)

**Issue 3 - Missing Values:**
- Age missing for 150 apartments (3%)
- Distance_to_subway missing for 75 apartments (1.5%)

**Your Tasks:**
1. Develop a strategy to handle each type of data quality issue
2. Explain how these issues would affect linear regression if left untreated
3. Propose validation methods to verify your cleaning decisions
4. Recommend robust modeling approaches as alternatives

## Correct Answer:

**1. Data Quality Handling Strategy:**

**Issue 1 - Extreme Outliers:**

**Rent Outliers (>$50,000):**
- **Investigation**: Check if these are legitimate luxury properties or data errors
- **Action**: 
  - If legitimate: Create separate model for luxury segment OR use log transformation
  - If errors: Remove from dataset OR cap at 99th percentile ($4,000)
- **Justification**: Extreme outliers can dominate loss function and skew parameter estimates

**Size Outliers (>10,000 sq ft):**
- **Investigation**: Verify if these are penthouses, commercial spaces, or data errors
- **Action**: 
  - If legitimate commercial: Remove (different market segment)
  - If residential luxury: Keep but consider log transformation
  - If data error: Correct using median for similar property type

**Age Outlier (200 years):**
- **Investigation**: Check building records, might be historic landmark
- **Action**: 
  - If legitimate historic: Keep (adds valuable diversity)
  - If error: Replace with median age for the neighborhood
  - Consider capping at maximum reasonable age (150 years)

**Issue 2 - Data Entry Errors:**

**0 Bedrooms with Large Size:**
- **Investigation**: Likely studio apartments miscoded or commercial space
- **Action**: 
  - Studios >500 sq ft: Recode as 1 bedroom
  - Studios <500 sq ft: Keep as 0 bedrooms (legitimate studios)
  - Very large (>1,000 sq ft): Investigate individually, possibly remove

**0 Bathrooms:**
- **Investigation**: Likely missing data rather than true zeros
- **Action**: 
  - Impute based on bedrooms: 1 bedroom → 1 bathroom, 2+ bedrooms → bedrooms/2
  - Alternative: Use median bathrooms for similar size/bedroom combination

**0 Distance to Subway:**
- **Investigation**: Could be legitimate (downtown) or missing data
- **Action**: 
  - Check property addresses against subway map
  - If legitimate downtown: Keep as 0
  - If missing: Impute using geocoding + distance calculation
  - If uncertain: Use median distance for neighborhood

**Issue 3 - Missing Values:**

**Missing Age (3%):**
- **Low impact**: Small percentage unlikely to bias results significantly
- **Strategy 1**: Mean/median imputation by neighborhood
- **Strategy 2**: Predictive imputation using size, bedrooms, rent as predictors
- **Strategy 3**: Create "age_unknown" indicator variable + impute median

**Missing Distance to Subway (1.5%):**
- **Geocoding approach**: Use address to calculate actual distance
- **Neighborhood imputation**: Use median distance for similar properties
- **Indicator variable**: Create "distance_unknown" flag + median imputation

**2. Impact on Linear Regression if Untreated:**

**Extreme Outliers Impact:**
- **Skewed parameters**: Outliers receive quadratic penalty in squared loss
- **Poor generalization**: Model optimizes for extreme cases rather than typical apartments
- **Unstable coefficients**: Small changes in outliers dramatically affect weights
- **Misleading R²**: High residuals from outliers inflate error metrics

**Data Entry Errors Impact:**
- **Biased relationships**: 0 bedrooms with large size creates false negative correlation
- **Inconsistent patterns**: Model learns incorrect feature relationships
- **Reduced predictive power**: Noise in features weakens signal detection
- **Interpretation issues**: Coefficients become less meaningful

**Missing Values Impact:**
- **Reduced sample size**: Many algorithms drop rows with any missing values
- **Selection bias**: If missingness isn't random, introduces systematic bias
- **Information loss**: Discarding otherwise good data reduces model power

**3. Validation Methods:**

**Cross-Reference Validation:**
- **External databases**: Compare with Zillow, Rent.com for price reasonableness
- **Geographic validation**: Use mapping APIs to verify distances and locations
- **Historical data**: Check property records for age verification

**Statistical Validation:**
- **Outlier detection**: Use IQR method, Z-scores, or isolation forests
- **Consistency checks**: bedrooms vs size, bathrooms vs bedrooms relationships
- **Distribution analysis**: Compare before/after cleaning distributions

**Business Logic Validation:**
- **Domain expert review**: Real estate professionals validate cleaning decisions
- **Market research**: Verify that cleaned data matches known market patterns
- **Sensitivity analysis**: Test model performance with different cleaning strategies

**Model-Based Validation:**
- **Hold-out testing**: Compare model performance on cleaned vs original data
- **Cross-validation**: Ensure cleaning doesn't introduce overfitting
- **Residual analysis**: Check if cleaning reduces systematic patterns in residuals

**4. Robust Modeling Approaches:**

**Robust Loss Functions:**
- **Huber loss**: Less sensitive to outliers than squared loss
  ```
  L_huber = { 0.5 * (y - ŷ)²     if |y - ŷ| ≤ δ
            { δ|y - ŷ| - 0.5δ²  otherwise
  ```
- **Mean Absolute Error (MAE)**: Linear penalty for large errors

**Transformation Approaches:**
- **Log transformation**: log(rent) reduces impact of extreme values
- **Robust scaling**: Use median and IQR instead of mean and std
- **Quantile regression**: Model different percentiles instead of mean

**Regularization Methods:**
- **Ridge regression**: Shrinks coefficients, reduces outlier influence
- **Lasso regression**: Can automatically select relevant features
- **Elastic Net**: Combines Ridge and Lasso benefits

**Ensemble Methods:**
- **Random subsampling**: Train multiple models on different data subsets
- **Bootstrap aggregating**: Average predictions across multiple bootstrap samples
- **Outlier-aware ensembles**: Give less weight to models trained on outlier-heavy subsets

**Alternative Algorithms:**
- **RANSAC**: Fits model to inliers only, ignores outliers
- **Theil-Sen estimator**: Median-based robust regression
- **M-estimators**: Generalization of maximum likelihood with robust loss functions

## Explanation:

**Data Quality Principles:**

1. **Investigate before acting**: Understanding the source of data issues guides appropriate treatment
2. **Document all decisions**: Track cleaning steps for reproducibility and validation
3. **Preserve information**: Prefer imputation over deletion when reasonable
4. **Validate cleaning**: Always check that cleaning improves model performance
5. **Consider domain context**: Real estate expertise helps distinguish errors from legitimate edge cases

**Best Practices:**
- Create separate validation dataset before any cleaning
- Use multiple cleaning strategies and compare results
- Monitor model performance on different data segments
- Implement automated data quality checks for production pipelines
- Regular retraining to catch new data quality issues

**Modern Tools:**
- Pandas profiling for automated EDA
- Great Expectations for data validation pipelines  
- Scikit-learn preprocessing for robust scaling and imputation
- Statistical libraries for outlier detection algorithms
