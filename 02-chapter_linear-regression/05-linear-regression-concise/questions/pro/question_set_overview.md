# Linear Regression Question Set - Instructor Overview

**Course:** Introduction to Deep Learning  
**Topic:** Linear Regression with High-Level APIs  
**Target Audience:** 3rd Year Computer Science Students  
**Source Material:** [d2l.ai Chapter 3.5 - Concise Implementation of Linear Regression](https://d2l.ai/chapter_linear-regression/linear-regression-concise.html)  
**Created by:** MiniMax Agent  
**Date:** September 2025

---

## Question Set Summary

This comprehensive question set contains **10 carefully designed questions** that test different levels of understanding according to Bloom's Taxonomy, distributed as follows:

### Distribution by Difficulty

| Difficulty Level | Count | Percentage | Questions |
|-----------------|-------|------------|-----------|
| **Foundational (Easy)** | 3 | 30% | 1, 2, 3 |
| **Application (Medium)** | 4 | 40% | 4, 5, 6, 7 |
| **Synthesis & Analysis (Hard)** | 2 | 20% | 8, 9 |
| **Coding Exercise** | 1 | 10% | 10 |

### Total Estimated Time: 2-3 hours

---

## Learning Objectives Coverage

### Primary Learning Objectives
✅ **LO1:** Understand advantages of high-level APIs vs. from-scratch implementation  
✅ **LO2:** Implement linear regression using PyTorch's `nn.LazyLinear` and related components  
✅ **LO3:** Configure loss functions (`nn.MSELoss`) and optimizers (`torch.optim.SGD`)  
✅ **LO4:** Debug common training issues and apply optimization strategies  
✅ **LO5:** Compare framework implementations and make informed technical decisions  
✅ **LO6:** Apply linear regression to real-world scenarios with practical constraints  

### Bloom's Taxonomy Coverage
- **Remember:** Basic concept recall (Questions 1-3)
- **Understand:** Explain relationships and processes (Questions 2, 4)
- **Apply:** Use concepts in new situations (Questions 4-7)
- **Analyze:** Break down complex problems (Questions 8-9)
- **Evaluate:** Make judgments and comparisons (Questions 6, 9)
- **Create:** Design solutions and implementations (Questions 8, 10)

---

## Individual Question Overview

### Foundational Questions (Easy - 30%)

#### **Question 1: Framework Advantages** `question_01_foundational.md`
- **Type:** Multiple Choice
- **Time:** 3-4 minutes
- **Focus:** Advantages of high-level APIs vs. manual implementation
- **Key Concepts:** Automatic differentiation, optimization, modularity

#### **Question 2: Lazy Initialization** `question_02_foundational.md`
- **Type:** True/False with Explanation
- **Time:** 4-5 minutes
- **Focus:** Understanding `nn.LazyLinear` and automatic shape inference
- **Key Concepts:** Lazy initialization, parameter inference

#### **Question 3: PyTorch Components** `question_03_foundational.md`
- **Type:** Fill-in-the-Blank
- **Time:** 3-4 minutes
- **Focus:** Basic PyTorch implementation components
- **Key Concepts:** `nn.LazyLinear`, `nn.MSELoss`, `torch.optim.SGD`

### Application Questions (Medium - 40%)

#### **Question 4: Hyperparameter Analysis** `question_04_application.md`
- **Type:** Scenario-Based Problem Solving
- **Time:** 8-10 minutes
- **Focus:** Learning rate tuning, data size effects, robust loss functions
- **Key Concepts:** Convergence analysis, Huber loss, overfitting

#### **Question 5: Multi-Output Regression** `question_05_application.md`
- **Type:** Practical Implementation Problem
- **Time:** 10-12 minutes
- **Focus:** Adapting linear regression for multiple outputs and feature scaling
- **Key Concepts:** Multi-target regression, scaling, data augmentation

#### **Question 6: Framework Comparison** `question_06_application.md`
- **Type:** Comparative Analysis Problem
- **Time:** 12-15 minutes
- **Focus:** PyTorch vs. TensorFlow vs. JAX trade-offs
- **Key Concepts:** Framework differences, deployment considerations, custom losses

#### **Question 7: Debugging & Optimization** `question_07_application.md`
- **Type:** Debugging and Optimization Problem
- **Time:** 10-12 minutes
- **Focus:** Diagnosing NaN losses, gradient explosion, performance optimization
- **Key Concepts:** Feature scaling, learning rates, batch processing, Adam vs. SGD

### Synthesis & Analysis Questions (Hard - 20%)

#### **Question 8: System Design** `question_08_synthesis.md`
- **Type:** Complex Design and Integration Problem
- **Time:** 20-25 minutes
- **Focus:** End-to-end ML system design with real-world constraints
- **Key Concepts:** Production ML, edge deployment, missing data, scalable architecture

#### **Question 9: Critical Evaluation** `question_09_synthesis.md`
- **Type:** Critical Evaluation and Research Integration
- **Time:** 18-22 minutes
- **Focus:** Evaluating technical claims and designing controlled experiments
- **Key Concepts:** Experimental design, trade-off analysis, educational pedagogy

### Coding Exercise (10%)

#### **Question 10: Complete Implementation** `question_10_coding.md`
- **Type:** Practical Coding Implementation
- **Time:** 25-30 minutes
- **Focus:** Debugging and completing PyTorch linear regression implementation
- **Key Concepts:** Full implementation, feature scaling, parameter comparison

---

## Assessment Guidelines

### Grading Distribution

| Question Type | Weight | Points per Question | Total Points |
|---------------|--------|-------------------|--------------|
| Foundational | 30% | 10 points | 30 points |
| Application | 40% | 10 points | 40 points |
| Synthesis & Analysis | 20% | 15 points | 30 points |
| Coding Exercise | 10% | 15 points | 15 points |
| **Total** | **100%** | - | **115 points** |

### Recommended Time Allocation
- **Exam Setting:** 2.5 hours
- **Assignment Setting:** 1 week (allowing for research and iteration)
- **Partial Assessment:** Select 5-7 questions for shorter evaluations

### Differentiated Assessment Options

**For Advanced Students:**
- Questions 8, 9, 10 (challenging synthesis and coding)
- Add bonus extensions to coding question

**For Standard Track:**
- Questions 1-7 (foundational + application)
- Provide starter code for more challenging parts

**For Struggling Students:**
- Questions 1-5 (foundational + basic application)
- Add guided scaffolding and hints

---

## Implementation Notes for Instructors

### Technical Requirements
- **Python 3.8+** with PyTorch, NumPy, scikit-learn
- **Jupyter notebooks** recommended for coding questions
- **Access to documentation** (d2l.ai, PyTorch docs) for reference

### Common Student Difficulties
1. **Feature scaling issues** - Emphasize in Question 10
2. **Learning rate selection** - Covered extensively in Questions 4, 7
3. **Framework syntax confusion** - Questions 3, 6 address this
4. **Debugging gradient problems** - Central to Question 7

### Extension Opportunities
- **Industry guest speaker** discussing production ML systems (relates to Question 8)
- **Framework comparison lab** implementing same model in multiple frameworks
- **Research project** investigating novel loss functions (builds on Question 4)

### Academic Integrity Considerations
- Questions are designed to require understanding, not memorization
- Coding question requires debugging skills that are difficult to plagiarize
- Synthesis questions require personal analysis and critical thinking

---

## Alignment with Course Objectives

### Course-Level Outcomes Supported
✅ **Technical Implementation:** Students can implement ML algorithms using modern frameworks  
✅ **Problem-Solving:** Students can debug and optimize ML training procedures  
✅ **Critical Analysis:** Students can evaluate technical trade-offs and make informed decisions  
✅ **Industry Preparation:** Students understand production considerations and best practices  

### Prerequisites Validated
- Basic Python programming
- Linear algebra fundamentals
- Understanding of gradient descent
- Familiarity with command-line tools

### Preparation for Advanced Topics
- Deep neural networks (natural extension from linear regression)
- Convolutional networks (similar PyTorch patterns)
- Production ML systems (architectural thinking from Questions 8-9)

---

## Answer Key and Solutions

Each question file contains:
- ✅ **Complete answer keys** with detailed explanations
- ✅ **Grading rubrics** with point allocations
- ✅ **Common mistake analysis** and partial credit guidelines
- ✅ **Extension suggestions** for advanced students

### Code Solutions
Question 10 includes:
- Complete working implementation
- Multiple solution approaches
- Performance comparisons
- Debugging strategies

---

## Future Updates and Maintenance

### Recommended Updates (Annually)
- Update framework versions and syntax as PyTorch evolves
- Incorporate new industry best practices
- Refresh real-world scenarios and examples
- Add emerging topics (e.g., new optimizers, deployment platforms)

### Assessment Analytics
Track student performance to identify:
- Questions that are too easy/difficult
- Concepts requiring additional instruction
- Common misconceptions requiring clarification

---

## Resources and References

### Primary Source Material
- **d2l.ai Chapter 3.5:** [Linear Regression Concise Implementation](https://d2l.ai/chapter_linear-regression/linear-regression-concise.html)

### Additional References
- PyTorch Documentation: `torch.nn`, `torch.optim`
- Industry ML Engineering Best Practices
- Academic papers on automatic differentiation
- Framework comparison studies

### Student Study Materials
- Practice notebooks with guided examples
- Video walkthrough of complex questions (8, 9, 10)
- Office hours focused on debugging common issues

---

*This question set is designed to provide comprehensive assessment of student understanding while preparing them for real-world deep learning applications. The balance of theoretical knowledge and practical implementation skills ensures students are well-prepared for advanced coursework and industry roles.*