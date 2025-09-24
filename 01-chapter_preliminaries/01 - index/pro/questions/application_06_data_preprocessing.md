# Question 06: Data Preprocessing Strategy (Application)

## Question Metadata
- **Question Number**: 06
- **Question Type**: Scenario-based Short Answer
- **Difficulty Level**: Medium (Application)
- **Learning Objective**: Test ability to apply data preprocessing concepts to real-world scenarios
- **Bloom's Taxonomy Level**: Apply/Analyze
- **Related Topics**: Data Preprocessing (2.2), Data Preparation, Missing Data Handling
- **Estimated Time to Answer**: 8-10 minutes

## Question

### Scenario:
You are working as a junior data scientist at a healthcare startup. Your team has collected a dataset containing patient information for predicting diabetes risk. The raw dataset has the following characteristics:

- **Size**: 10,000 patients
- **Features**: Age, BMI, Blood Pressure, Glucose Level, Family History, Exercise Hours
- **Target**: Diabetes Risk (High/Medium/Low)

**Data Quality Issues Discovered**:
1. 15% of BMI values are missing
2. Blood Pressure column contains both systolic/diastolic format ("120/80") and single values ("120")
3. Family History is stored as free text ("mother had diabetes", "no family history", "diabetic grandmother")
4. Exercise Hours ranges from 0.5 to 168 hours per week (some clearly erroneous)
5. Age column includes some negative values and values over 150

### Your Task:
Design a comprehensive data preprocessing strategy that addresses each issue. For each problem, explain:
1. **The preprocessing technique** you would use
2. **Why** this technique is appropriate for this specific issue
3. **Potential risks** or limitations of your chosen approach
4. **How you would validate** that your preprocessing was successful

## Expected Answer Framework

### Issue 1: Missing BMI Values (15%)
**Technique**: Multiple approaches possible - sample answer:
- Use median imputation or k-NN imputation
- Consider creating a "BMI_missing" indicator variable

**Why Appropriate**:
- Median is robust to outliers common in medical data
- K-NN considers similar patients for imputation
- Indicator variable preserves information about missingness pattern

**Risks**:
- May introduce bias if data is not missing at random
- Could mask important patterns in missing data
- Imputed values may not reflect true distribution

**Validation**:
- Compare distribution of imputed vs. original values
- Cross-validation with artificially created missing data
- Check correlation patterns before/after imputation

### Issue 2: Inconsistent Blood Pressure Format
**Technique**:
- Parse both formats using regex patterns
- Extract systolic and diastolic as separate features
- Handle single values as systolic only or estimate diastolic

**Why Appropriate**:
- Preserves all available information
- Creates consistent format for modeling
- Both systolic and diastolic are clinically relevant

**Risks**:
- Assumption about single values may be incorrect
- Parsing errors could introduce noise
- May need domain expertise for proper handling

**Validation**:
- Manual review of parsed samples
- Check for reasonable systolic/diastolic ranges
- Validate parsing logic with medical professionals

### Issue 3: Free Text Family History
**Technique**:
- Text preprocessing: lowercase, remove punctuation
- Extract structured information using NLP or rule-based approach
- Create binary/categorical variables (has_family_history, relation_type, etc.)

**Why Appropriate**:
- Converts unstructured data to model-ready format
- Preserves semantic meaning of family history information
- Enables quantitative analysis of categorical relationships

**Risks**:
- May lose nuanced information in text
- Rule-based extraction might miss edge cases
- Requires domain knowledge for proper categorization

**Validation**:
- Manual review of categorization accuracy
- Inter-annotator agreement if multiple reviewers
- Test on holdout set of manually labeled examples

### Issue 4: Erroneous Exercise Hours
**Technique**:
- Set reasonable bounds (e.g., 0-50 hours per week)
- Use statistical outlier detection (IQR method, z-score)
- Consider data transformation or winsorization

**Why Appropriate**:
- Removes physically impossible values
- Maintains realistic data distribution
- Prevents outliers from dominating model training

**Risks**:
- May remove legitimate extreme values
- Threshold selection requires domain knowledge
- Could introduce bias against certain populations

**Validation**:
- Review removed values for patterns
- Consult domain experts on reasonable ranges
- Compare model performance with/without outlier removal

### Issue 5: Invalid Age Values
**Technique**:
- Remove records with negative ages
- Set maximum age threshold (e.g., 120 years)
- Consider if extreme ages are data entry errors

**Why Appropriate**:
- Ensures data logical consistency
- Prevents impossible values from affecting model
- Maintains data quality standards

**Risks**:
- May lose valid data if threshold too conservative
- Could introduce sampling bias
- Legitimate centenarians might be excluded

**Validation**:
- Document all removed records
- Check age distribution before/after cleaning
- Verify threshold choice with domain experts

## Scoring Rubric

**Excellent (90-100%)**:
- Addresses all 5 issues with appropriate techniques
- Demonstrates deep understanding of preprocessing principles
- Shows awareness of risks and validation strategies
- Connects choices to healthcare domain context

**Good (75-89%)**:
- Addresses 4-5 issues with mostly appropriate techniques
- Shows good understanding of preprocessing concepts
- Includes some risk assessment and validation
- Generally appropriate for domain

**Satisfactory (60-74%)**:
- Addresses 3-4 issues with basic appropriate techniques
- Shows basic understanding of preprocessing
- Limited discussion of risks/validation
- Some domain awareness

**Needs Improvement (<60%)**:
- Addresses fewer than 3 issues
- Inappropriate or missing techniques
- No consideration of risks or validation
- Lacks domain context awareness

## Learning Connection
This question integrates multiple concepts from Section 2.2 (Data Preprocessing):
- Reading and parsing datasets
- Data preparation techniques
- Conversion to tensor format considerations
- Real-world data quality challenges

## Industry Relevance
Data preprocessing typically consumes 60-80% of a data scientist's time in real projects. This scenario reflects common challenges in healthcare analytics, financial services, and other domains where data quality is critical for model reliability and regulatory compliance.

---
*Author: MiniMax Agent*  
*Course: Introduction to Deep Learning*  
*Chapter: 2. Preliminaries - Data Preprocessing*