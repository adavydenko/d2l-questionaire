# Question 6: Dataset Size and Generalization

**Question Type:** Scenario Analysis  
**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of relationship between data size, model complexity, and generalization
**Estimated Time:** 4-5 minutes

## Question:
Consider two scenarios:

**Scenario A:** You have 1,000 examples and are choosing between a linear model (10 parameters) and a neural network (10,000 parameters).

**Scenario B:** You have 1,000,000 examples and are choosing between the same linear model (10 parameters) and neural network (10,000 parameters).

For each scenario, predict which model is more likely to generalize better and explain your reasoning using concepts from the chapter.

## Correct Answer:

### Scenario A (1,000 examples):
**Prediction:** Linear model likely generalizes better

**Reasoning:**
- **Parameter-to-data ratio:** Neural network has 10,000 parameters vs 1,000 examples (10:1 ratio)
- **Overfitting risk:** High complexity model with limited data leads to memorization
- **Sample complexity:** Complex models require more data to learn generalizable patterns
- **Occam's razor:** Simpler model preferred when data is limited

### Scenario B (1,000,000 examples):
**Prediction:** Neural network likely generalizes better

**Reasoning:**
- **Sufficient data:** 1M examples can support 10,000 parameters (100:1 data-to-parameter ratio)
- **Representation power:** Neural network can capture complex patterns that linear model cannot
- **Underfitting risk:** Linear model may be too simple for complex underlying patterns
- **Empirical evidence:** Deep learning excels with large datasets (ImageNet examples from chapter)

### Key Principles Applied:
1. **"Complex models need more data"** - fundamental rule from the chapter
2. **Model capacity matching:** Match model complexity to available data
3. **Bias-variance tradeoff:** Balance between model expressiveness and overfitting risk

## Related Concepts:
- Sample complexity theory
- Model capacity
- Bias-variance tradeoff
- Deep learning scalability
- Parameter efficiency