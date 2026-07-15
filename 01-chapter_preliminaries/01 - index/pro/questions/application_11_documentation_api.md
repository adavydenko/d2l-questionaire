# Question 11: Documentation and API Usage (Application)

## Question Metadata
- **Question Number**: 11
- **Question Type**: Practical Scenario with Problem-Solving
- **Difficulty Level**: Medium (Application)
- **Learning Objective**: Test ability to apply documentation navigation skills and API usage strategies in real development scenarios
- **Bloom's Taxonomy Level**: Apply/Analyze
- **Related Topics**: Documentation (2.7), API Navigation, Problem-solving skills
- **Estimated Time to Answer**: 8-10 minutes

## Question

### Scenario: New Framework Integration
You're a junior developer tasked with implementing a custom neural network layer using a new deep learning framework called "DeepFlow" (fictional). You need to create a layer that performs element-wise multiplication followed by a learnable bias addition, but you're unfamiliar with this specific framework.

**Your Goal**: Implement a "MultiplyBias" layer that:
1. Takes two input tensors of the same shape
2. Performs element-wise multiplication
3. Adds a learnable bias parameter
4. Returns the result

**Available Resources**:
- Framework documentation website
- API reference
- Community forums
- Example repositories
- Official tutorials

### Part A: Documentation Strategy (3 points)

1. **Prioritize your approach**: You are **new to DeepFlow but are an experienced Python developer** who needs to implement a specific, well-defined layer quickly. List the **three most important** types of documentation/resources you would consult **in order of priority**, and explain why you chose this sequence for someone with this background. (Note: the graded criterion is the quality of the justification for the chosen order, not the specific order itself.)

2. **Search strategy**: For each resource type, provide **specific search terms or questions** you would use to find relevant information.

3. **Information validation**: How would you verify that the information you find is accurate and current?

### Part B: API Discovery Process (4 points)

While exploring the documentation, you encounter the following partial API information:

```python
# Found in API reference - incomplete information
class DeepFlow.Layer:
    def __init__(self, name=None):
        # Base class for all layers
        pass
    
    def build(self, input_shape):
        # Called to create layer parameters
        # TODO: What parameters are available?
        pass
    
    def call(self, inputs):
        # Forward pass computation
        # TODO: How to access parameters?
        return inputs

# Found elsewhere - parameter creation hints
DeepFlow.Variable(shape, initializer='random', trainable=True)
DeepFlow.multiply(tensor1, tensor2)  # Element-wise multiplication
DeepFlow.add(tensor1, tensor2)      # Element-wise addition
```

1. **Identify missing information**: What critical information do you still need to implement your layer?

2. **Research plan**: Where specifically would you look for each piece of missing information?

3. **Implementation hypothesis**: Based on the available information, write a **skeleton implementation** of your MultiplyBias layer with TODO comments for missing parts.

4. **Testing strategy**: How would you test your implementation to ensure it works correctly?

### Part C: Problem-Solving and Community Engagement (3 points)

After implementing your initial version, you encounter this error:

```
Error: Cannot add bias with shape (64,) to tensor with shape (32, 64, 28, 28)
Broadcasting failed: incompatible shapes
```

1. **Diagnostic approach**: What steps would you take to understand and solve this error?

2. **Community resources**: How would you effectively use forums/community resources if documentation doesn't provide a clear solution?

3. **Knowledge documentation**: Once you solve the problem, how would you document your solution for future reference and team members?

## Expected Answer

### Part A: Documentation Strategy

**1. Priority Order with Rationale**:

*Full marks are awarded for any internally consistent priority order that is well-justified for an experienced developer facing a concrete implementation task. Two common defensible orderings are shown below.*

**Option A — Tutorials first (suitable when framework conventions are unfamiliar):**
- **Priority 1: Official Tutorials/Getting Started Guide** — Provides structured examples of framework conventions (layer subclassing pattern, parameter registration idiom) before diving into raw API signatures. For a developer who has never seen DeepFlow's conventions, tutorials surface the relevant patterns faster than scanning the API reference.
- **Priority 2: API Reference Documentation** — Authoritative source for precise method signatures and parameter options once conventions are understood.
- **Priority 3: Example Repositories/Code Samples** — Confirms real-world usage and reveals edge-case patterns not covered by tutorials.

**Option B — API reference first (suitable when the task is narrow and well-specified):**
- **Priority 1: API Reference Documentation** — Because the layer's contract is already fully defined (element-wise multiply + learnable bias), the developer needs precise signatures for `DeepFlow.Layer`, `build()`, and `Variable`. The API reference is the authoritative source and avoids reading tutorial content unrelated to the task.
- **Priority 2: Official Tutorials/Getting Started Guide** — Used to fill gaps in framework conventions (e.g., how parameters are registered) if the API reference is incomplete.
- **Priority 3: Example Repositories/Code Samples** — Validates the approach and uncovers common pitfalls.

*Either ordering earns full credit provided the student explicitly ties the choice to the developer's experience level and the specificity of the task.*

**2. Search Strategies**:

**Tutorials**: 
- "DeepFlow custom layer tutorial"
- "How to create custom layers in DeepFlow"
- "DeepFlow layer parameters guide"

**API Reference**:
- "DeepFlow.Layer class methods"
- "DeepFlow parameter creation"
- "DeepFlow.Variable documentation"
- "DeepFlow tensor operations"

**Example Repositories**:
- "DeepFlow custom layer examples"
- "multiply bias layer implementation"
- GitHub search: "DeepFlow extend layer"

**3. Information Validation**:
- **Version compatibility**: Check documentation version matches your framework version
- **Official sources**: Prioritize official documentation over third-party tutorials
- **Recency**: Look for "last updated" dates and recent commit activity
- **Cross-reference**: Verify information across multiple sources
- **Community validation**: Check upvotes/ratings on forum answers

### Part B: API Discovery Process

**1. Missing Critical Information**:
- How to create and store parameters in the `build()` method
- How to access created parameters in the `call()` method
- Parameter initialization options and best practices
- Input shape handling and validation
- Error handling and edge cases
- Broadcasting requirements for bias addition

**2. Research Plan**:

**Parameter Creation & Storage**:
- Look in: Layer development tutorial, API reference for Layer.build()
- Search: "DeepFlow Layer parameters", "self.add_parameter", "Variable in Layer"

**Parameter Access**:
- Look in: API reference for Layer.call(), parameter management docs
- Search: "DeepFlow Layer forward pass", "access layer parameters"

**Broadcasting & Shape Handling**:
- Look in: Tensor operations guide, troubleshooting docs
- Search: "DeepFlow broadcasting", "tensor shape manipulation"

**3. Skeleton Implementation**:
```python
class MultiplyBias(DeepFlow.Layer):
    def __init__(self, name="multiply_bias"):
        super().__init__(name=name)
        # TODO: Any initialization parameters needed?
    
    def build(self, input_shape):
        # input_shape should be tuple of two tensor shapes
        # TODO: How to validate input_shape format?
        # TODO: Extract bias shape from input shapes
        # TODO: How to create and store bias parameter?
        # self.bias = self.add_parameter(...)  # ???
        # TODO: Call super().build()?
        pass
    
    def call(self, inputs):
        # inputs should be list/tuple of two tensors
        # TODO: Validate inputs length and shapes match
        input1, input2 = inputs  # TODO: Error handling?
        
        # Element-wise multiplication
        multiplied = DeepFlow.multiply(input1, input2)
        
        # Add bias - TODO: Handle broadcasting properly
        # TODO: How to access self.bias parameter?
        result = DeepFlow.add(multiplied, self.bias)
        
        return result
```

**4. Testing Strategy**:
```python
# Test plan:
# 1. Unit test with simple known inputs
import numpy as np

# Create test tensors
input1 = DeepFlow.constant([[1, 2], [3, 4]])
input2 = DeepFlow.constant([[2, 3], [4, 5]])

# Expected result (manual calculation)
expected_multiply = [[2, 6], [12, 20]]
# expected_final = expected_multiply + bias (after knowing bias values)

# 2. Test parameter creation and accessibility
layer = MultiplyBias()
layer.build([input1.shape, input2.shape])
assert hasattr(layer, 'bias'), "Bias parameter not created"

# 3. Test forward pass
result = layer.call([input1, input2])
assert result.shape == input1.shape, "Output shape incorrect"

# 4. Test gradient computation (if supported)
# TODO: Framework-specific gradient testing
```

### Part C: Problem-Solving and Community Engagement

**1. Diagnostic Approach**:

**Step 1: Understand the Error**
- Analyze shapes: bias (64,) vs tensor (32, 64, 28, 28)
- Identify issue: Broadcasting mismatch in dimensions
- Research question: "How does DeepFlow handle broadcasting?"

**Step 2: Investigate Broadcasting Rules**
- Check DeepFlow broadcasting documentation
- Compare with NumPy/PyTorch broadcasting (likely similar)
- Test with simple examples to understand behavior

**Step 3: Identify Solution**
- Need to reshape bias for proper broadcasting
- Likely solutions: `bias.reshape(1, 64, 1, 1)` or `bias.view(1, -1, 1, 1)`
- Find framework-specific reshape/view methods

**Step 4: Implement and Test**
- Try different reshape approaches
- Validate with simple test cases
- Ensure gradients flow properly

**2. Community Resource Usage**:

**Forum Question Structure**:
```
Title: "DeepFlow broadcasting error: adding bias (64,) to tensor (32,64,28,28)"

Tags: [deepflow, broadcasting, custom-layer, error]

Question:
- Clear problem description
- Minimal reproducible example
- Error message included
- What I've already tried
- Specific ask: "How should I reshape bias for broadcasting?"
```

**Best Practices**:
- Search existing questions first
- Provide minimal, complete code example
- Show what you've already attempted
- Be specific about framework version
- Follow community guidelines
- Respond to clarification requests promptly

**3. Knowledge Documentation**:

**Personal Documentation**:
```markdown
# DeepFlow Broadcasting Solutions

## Problem: Bias Addition Broadcasting Error
**Error**: Cannot add bias (64,) to tensor (32,64,28,28)

## Root Cause
DeepFlow follows NumPy broadcasting rules. 1D bias needs explicit reshaping for 4D tensors.

## Solution
```python
# In layer's call method:
bias_reshaped = self.bias.view(1, -1, 1, 1)  # (64,) -> (1,64,1,1)
result = DeepFlow.add(multiplied, bias_reshaped)
```

## Alternative Solutions
- `bias.unsqueeze(0).unsqueeze(2).unsqueeze(3)`
- `bias[None, :, None, None]` (if supported)

## Key Learnings
- Always check tensor shapes in custom layers
- DeepFlow broadcasting matches PyTorch conventions
- Use `.view()` for explicit reshaping
```

**Team Knowledge Base**:
- Create wiki page for "DeepFlow Common Issues"
- Share in team Slack/chat with context
- Add to team's custom layer template repository
- Include in code review checklist for broadcasting issues

## Scoring Rubric

**Part A (3 points)**:
- Priority strategy with reasoning: 1 point
- Search terms and strategy: 1 point
- Information validation approach: 1 point

**Part B (4 points)**:
- Identify missing information: 1 point
- Research plan: 1 point
- Implementation skeleton: 1 point
- Testing strategy: 1 point

**Part C (3 points)**:
- Diagnostic approach: 1 point
- Community engagement strategy: 1 point
- Knowledge documentation: 1 point

## Learning Connections
This integrates documentation skills from Section 2.7:
- **Functions and Classes in Module (2.7.1)**: Finding relevant APIs
- **Specific Functions and Classes (2.7.2)**: Understanding detailed usage
- **Problem-solving aptitude**: Essential skill for deep learning practitioners
- **Community engagement**: Real-world development collaboration

## Professional Skills Developed
- **Independent learning**: Navigating new technologies
- **Research methodology**: Efficient information gathering
- **Problem diagnosis**: Systematic error analysis
- **Communication**: Effective technical questions and documentation
- **Knowledge sharing**: Team collaboration and documentation

*Course: Introduction to Deep Learning*  
*Chapter: 2. Preliminaries - Documentation*
