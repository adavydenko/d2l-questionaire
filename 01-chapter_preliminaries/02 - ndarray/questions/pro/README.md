# Deep Learning Question Set: N-dimensional Arrays (Tensors)
## Course: Introduction to Deep Learning - Chapter 2.1

### Overview
This comprehensive question set covers fundamental concepts of n-dimensional arrays (tensors) across major deep learning frameworks (PyTorch, MXNet, JAX, TensorFlow). The questions are designed for 3rd year computer science students with basic Linux/Python knowledge.

### Question Distribution

**Total Questions: 12**
- **Foundational Questions (Easy):** 4 questions (33%) - Questions 1-4
- **Application Questions (Medium):** 5 questions (42%) - Questions 5-9  
- **Synthesis & Analysis (Hard):** 2 questions (17%) - Questions 10-11
- **Coding Exercise:** 1 question (8%) - Question 12

### Content Coverage

#### Core Concepts Tested:
1. **Tensor Fundamentals** - Definition, terminology, framework relationships
2. **Tensor Creation** - arange, zeros, ones, randn, from lists
3. **Properties & Inspection** - shape, size/numel attributes
4. **Indexing & Slicing** - Python-style indexing, negative indices, ranges
5. **Reshaping Operations** - reshape(), auto-inference with -1
6. **Mathematical Operations** - Elementwise, binary, concatenation
7. **Broadcasting Mechanism** - Shape compatibility, expansion rules
8. **Memory Management** - In-place operations, framework differences
9. **Framework Integration** - Conversion between PyTorch/MXNet/JAX/TensorFlow
10. **Practical Applications** - Computer vision preprocessing, attention mechanisms

#### Framework Coverage:
- **PyTorch** - Mutable tensors, GPU acceleration, autograd integration
- **MXNet** - Similar to PyTorch, NumPy-like interface
- **JAX** - Immutable arrays, JIT compilation, explicit PRNG
- **TensorFlow** - Variables for mutability, tf.function optimization
- **NumPy** - Universal interchange format

### Question Details

#### Foundational Questions (Easy - 30%)

**Question 1: Tensor Fundamentals** 
- *Type:* Multiple Choice
- *Time:* 2 minutes
- *Focus:* Basic tensor terminology and definitions

**Question 2: Tensor Creation Methods**
- *Type:* Fill-in-the-blank  
- *Time:* 3 minutes
- *Focus:* Basic creation functions (arange, zeros, ones, randn)

**Question 3: Tensor Properties**
- *Type:* True/False with Explanation
- *Time:* 2 minutes
- *Focus:* Shape, size/numel attributes across frameworks

**Question 4: Basic Indexing and Slicing**
- *Type:* Multiple Choice
- *Time:* 3 minutes  
- *Focus:* Python slice notation, axis indexing

#### Application Questions (Medium - 40%)

**Question 5: Tensor Reshaping Application**
- *Type:* Short Answer with Code
- *Time:* 5 minutes
- *Focus:* Practical reshaping for neural network inputs

**Question 6: Elementwise Operations in Practice**
- *Type:* Scenario-based Problem Solving
- *Time:* 6 minutes
- *Focus:* Image normalization using broadcasting

**Question 7: Concatenation and Data Assembly**
- *Type:* Practical Problem Solving
- *Time:* 5 minutes
- *Focus:* Combining datasets along different axes

**Question 8: Memory Management and In-Place Operations**
- *Type:* Analysis and Problem Solving
- *Time:* 7 minutes
- *Focus:* Memory efficiency, framework mutability differences

**Question 9: Broadcasting Mechanism Application**
- *Type:* Complex Scenario Analysis
- *Time:* 8 minutes
- *Focus:* Attention mechanism tensor operations

#### Synthesis & Analysis Questions (Hard - 20%)

**Question 10: Framework Comparison and Design Decisions**
- *Type:* Essay/Analytical Discussion
- *Time:* 12 minutes
- *Focus:* Framework selection for large-scale deep learning projects

**Question 11: Framework Integration and Migration Strategy**
- *Type:* Complex Design Problem
- *Time:* 10 minutes
- *Focus:* Multi-framework system design and tensor interchange

#### Coding Exercise (10%)

**Question 12: Comprehensive Coding Challenge**
- *Type:* Multi-part Programming Exercise
- *Time:* 15 minutes
- *Focus:* Practical implementation across frameworks with error handling

### Learning Objectives Alignment

**Bloom's Taxonomy Coverage:**
- **Remember (Questions 1-3):** Basic facts, terminology, properties
- **Understand (Questions 4-6):** Concepts, broadcasting, indexing
- **Apply (Questions 7-9):** Practical scenarios, data processing
- **Analyze (Questions 10-11):** Framework trade-offs, system design
- **Create (Question 12):** Original implementations, integration

### Assessment Features

#### Each Question Includes:
- Clear learning objective
- Difficulty level and estimated time
- Comprehensive answer key with explanations
- Common misconceptions addressed
- Related concepts for further study
- Framework-specific considerations

#### Real-World Connections:
- Computer vision preprocessing pipelines
- Attention mechanisms in transformers
- Memory optimization for large-scale training
- Multi-framework production systems
- Research to production migration strategies

### Instructor Notes

#### Grading Guidelines:
- **Easy questions:** Focus on correctness and basic understanding
- **Medium questions:** Evaluate application and reasoning process
- **Hard questions:** Assess critical thinking and synthesis ability
- **Coding exercise:** Test implementation skills and error handling

#### Extensions:
- Questions can be adapted for different frameworks
- Coding exercises can be extended with GPU considerations
- Advanced students can explore custom operation implementation
- Group projects can focus on multi-framework benchmarking

### Technical Requirements

#### Software Dependencies:
- Python 3.7+
- NumPy
- At least one of: PyTorch, JAX, TensorFlow, MXNet
- Jupyter notebooks recommended for coding questions

#### Hardware Considerations:
- CPU sufficient for all questions
- GPU access beneficial for performance discussions
- Memory limitations may affect large tensor examples

### Additional Resources

To supplement this question set, students should review:
- Original d2l.ai chapter material
- Framework-specific documentation
- Broadcasting visualization tools
- Memory profiling utilities
- Multi-framework comparison studies

This question set provides a thorough assessment of student understanding across all major aspects of tensor manipulation in deep learning frameworks, preparing them for advanced topics in neural network implementation and optimization.