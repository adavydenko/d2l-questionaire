# Question 3: Foundational - One-Hot Encoding

## Difficulty Level: Easy

## Learning Objective
Test basic understanding of categorical feature encoding techniques.

## Question
What happens to the feature count after applying one-hot encoding to categorical features in the housing dataset?

**Fill in the blank:**
After preprocessing, the number of features increases from the original ______ features to ______ features (excluding ID and label columns).

## Correct Answer
79 to 331

## Detailed Explanation
The chapter explicitly states: "You can see that this conversion increases the number of features from 79 to 331 (excluding ID and label columns)."

**Why this increase occurs:**
- **Original categorical features:** Features like "MSZoning" with values "RL", "RM", etc.
- **One-hot expansion:** Each categorical feature gets expanded into multiple binary indicator features
- **Example:** "MSZoning" becomes "MSZoning_RL" and "MSZoning_RM" (each with values 0 or 1)
- **Pandas automation:** The `pd.get_dummies(features, dummy_na=True)` function automatically creates these binary features

**Impact:** This dramatic increase (from 79 to 331) shows how categorical features with many possible values can significantly expand the feature space, which has implications for model complexity and computational requirements.

## Estimated Time to Answer
1-2 minutes

## Related Concepts/Topics
- Categorical feature encoding
- One-hot encoding vs other encoding methods
- Feature dimensionality expansion
- Sparse vs dense representations