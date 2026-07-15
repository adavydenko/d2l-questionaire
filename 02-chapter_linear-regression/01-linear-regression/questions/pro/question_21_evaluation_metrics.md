# Question 21: Performance Evaluation Metrics Comparison

**Question Type**: Comparative Analysis  
**Difficulty Level**: Medium  
**Learning Objective**: Compare and select appropriate evaluation metrics for different linear regression scenarios  
**Estimated Time**: 6 minutes  
**Related Concepts**: Evaluation Metrics, Model Performance, Business Metrics, Statistical Validation

## Question:

You've trained linear regression models for three different business applications. For each scenario, you need to select the most appropriate evaluation metric and explain why.

**Scenario A: Medical Drug Dosage Prediction**
- Predicting optimal drug dosage (mg) for patients
- Target range: 10-500 mg
- **Critical requirement**: Errors in high dosages are much more dangerous than errors in low dosages
- **Safety concern**: Overdoses can be life-threatening

**Scenario B: Real Estate Price Estimation**
- Predicting house prices for mortgage applications
- Target range: $100,000 - $2,000,000
- **Business requirement**: Percentage errors matter more than absolute errors
- **Stakeholder need**: Easy interpretation of prediction quality

**Scenario C: Inventory Demand Forecasting**
- Predicting weekly product demand (units)
- Target range: 0 - 10,000 units
- **Business constraint**: Underestimation leads to stockouts (lost sales)
- **Cost asymmetry**: Stockout cost >> holding cost

**Available Metrics:**
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)  
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- Weighted Mean Squared Error — where the weight for each observation is a function of the true target value y (e.g., w(y) = 1 + (y/y_max)² for dosage, or any monotone function you justify from the scenario). You must specify your weight function explicitly.
- R² (coefficient of determination)

**For each scenario:**
1. Select the most appropriate primary evaluation metric
2. Justify your choice based on business requirements
3. Suggest a secondary metric for additional insights
4. Explain what each selected metric tells you about model performance

## Correct Answer:

**Scenario A: Medical Drug Dosage Prediction**

**Primary Metric: Weighted Mean Squared Error (with higher weights for high dosages)**

**Custom Weight Function:**
```
weight(y_true) = 1 + (y_true / max_dosage)²
# Higher dosages get exponentially higher weights
```

**Justification:**
- **Safety-critical**: Errors at high dosages are disproportionately dangerous
- **Risk-aware**: Quadratic penalty (from squaring) aligns with exponential risk increase
- **Customizable**: Can adjust weights based on medical research and safety profiles
- **Interpretable**: Clear connection between metric and safety outcomes

**Secondary Metric: MAE (stratified by dosage ranges)**
- **Complementary insight**: Shows average error magnitude in interpretable units (mg)
- **Range-specific analysis**: Track performance separately for low (10-100mg), medium (100-300mg), high (300-500mg) dosages
- **Clinical relevance**: Doctors can understand "average error of 5mg" more easily than weighted MSE values

**Performance Interpretation:**
- **Weighted MSE = 150**: Lower values critical, focus on reducing high-dosage errors
- **Stratified MAE**: Low range: 2mg, Medium range: 5mg, High range: 12mg - shows where model struggles most

**Scenario B: Real Estate Price Estimation**

**Primary Metric: Mean Absolute Percentage Error (MAPE)**

**Formula:** MAPE = (1/n) × Σ|((y_true - y_pred) / y_true) × 100|

**Justification:**
- **Scale-invariant**: 5% error has same meaning whether house costs $200K or $1M
- **Business-relevant**: Mortgage lenders think in percentage terms (loan-to-value ratios)
- **Interpretable**: "Average error of 8%" is immediately understandable to stakeholders
- **Fair comparison**: Doesn't bias evaluation toward expensive properties

**Secondary Metric: R² (coefficient of determination)**
- **Model quality**: Shows how much variance the model explains
- **Benchmark comparison**: Standard metric for comparing regression models
- **Goodness of fit**: Helps assess overall model effectiveness

**Performance Interpretation:**
- **MAPE = 8.5%**: On average, predictions are within 8.5% of actual prices
- **R² = 0.78**: Model explains 78% of price variation, indicating good predictive power
- **Business translation**: Most predictions within acceptable range for lending decisions

**Scenario C: Inventory Demand Forecasting**

**Primary Metric: Asymmetric Mean Squared Error**

**Custom Loss Function:**
```
Asymmetric_MSE = (1/n) × Σ[ w₁(y_pred - y_true)² if y_pred > y_true  (overestimate)
                         w₂(y_true - y_pred)² if y_pred < y_true  (underestimate) ]
where w₁ = 1 (overestimate penalty) and w₂ = 5 (underestimate penalty)
```

**Justification:**
- **Cost-aware**: Reflects actual business costs of different error types
- **Strategic alignment**: Penalizes stockouts (underestimation) more heavily than overstock
- **Decision-relevant**: Guides model toward business-optimal predictions
- **Customizable**: Can adjust weights based on profit margins and holding costs

**Secondary Metric: Mean Absolute Error (MAE)**
- **Baseline understanding**: Shows average prediction error in units
- **Operational planning**: Helps with buffer stock calculations
- **Symmetric view**: Provides balanced assessment alongside asymmetric primary metric

**Performance Interpretation:**
- **Asymmetric MSE = 850**: Accounts for business costs, lower values mean better profit alignment
- **MAE = 125 units**: On average, predictions are off by 125 units
- **Business impact**: Can calculate expected stockout frequency and holding costs

## Explanation:

**Metric Selection Framework:**

**1. Business Context Analysis:**
- **Error consequences**: How do different types of errors affect business outcomes?
- **Stakeholder needs**: What metrics do decision-makers understand and trust?
- **Cost structure**: Are all errors equally problematic or asymmetric?
- **Scale sensitivity**: Do percentage or absolute errors matter more?

**2. Mathematical Properties:**

**Mean Absolute Error (MAE):**
- **Pros**: Robust to outliers, interpretable units, symmetric
- **Cons**: Not differentiable at zero, doesn't penalize large errors heavily
- **Best for**: When all errors are equally problematic

**Mean Squared Error (MSE):**
- **Pros**: Differentiable, penalizes large errors, mathematical convenience
- **Cons**: Sensitive to outliers, units are squared
- **Best for**: When large errors are disproportionately bad

**Root Mean Squared Error (RMSE):**
- **Pros**: Same units as target, interpretable, penalizes large errors
- **Cons**: Still sensitive to outliers
- **Best for**: When you want MSE properties with interpretable scale

**Mean Absolute Percentage Error (MAPE):**
- **Pros**: Scale-invariant, percentage interpretation, stakeholder-friendly
- **Cons**: Undefined for zero targets, biased toward underestimation
- **Best for**: When relative errors matter more than absolute errors

**3. Advanced Considerations:**

**Custom Weights:**
- Use when business costs are asymmetric or non-uniform
- Require domain expertise to set appropriate weights
- Should reflect actual business impact, not just mathematical convenience

**Multiple Metrics:**
- Primary metric drives optimization and model selection
- Secondary metrics provide additional insights and validation
- Helps detect overfitting to single metric

**Temporal Considerations:**
- Some metrics may be more stable over time
- Consider seasonal effects and concept drift
- Regular metric evaluation ensures continued relevance

**Best Practices:**

1. **Align with business objectives**: Metrics should reflect actual business value
2. **Consider multiple perspectives**: Use 2-3 complementary metrics
3. **Document rationale**: Explain why specific metrics were chosen
4. **Monitor over time**: Track metric stability and business correlation
5. **Validate with stakeholders**: Ensure chosen metrics drive correct decisions
6. **Regular review**: Reassess metric relevance as business evolves

**Common Pitfalls:**
- Using academic metrics without business justification
- Optimizing for metrics that don't reflect true business value
- Ignoring metric limitations and edge cases
- Failing to communicate metric meaning to stakeholders
- Using single metric without considering alternative perspectives
