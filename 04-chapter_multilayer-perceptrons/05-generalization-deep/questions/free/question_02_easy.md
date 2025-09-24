# Question 2: Foundational Knowledge

**Type:** True/False with Explanation  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of over-parametrization in deep networks

## Question Text
True or False: Deep neural networks typically have fewer parameters than the number of training examples, similar to classical linear models.

**If false, explain why and provide the correct characterization.**

## Correct Answer
**False**

## Detailed Explanation
**False:** Unlike classical linear models which tend to have fewer parameters than examples, deep networks tend to be over-parametrized. This means they have many more parameters than are needed to fit the training data, and for most tasks are capable of perfectly fitting the training set.

**Correct characterization:** Deep neural networks are typically over-parametrized, possessing many more parameters than the number of training examples. This over-parametrization allows them to interpolate the training data (fitting it perfectly) and causes them to behave more like nonparametric models in some ways.

**Key implications:**
- Deep networks can achieve zero training error even on large datasets
- They operate in an "interpolation regime"
- Classical complexity-based generalization bounds may not apply
- The focus shifts from fitting training data to reducing overfitting

## Estimated Time to Answer
3-4 minutes

## Related Concepts/Topics
- Over-parametrization
- Interpolation regime
- Classical vs deep learning paradigms
- Model complexity