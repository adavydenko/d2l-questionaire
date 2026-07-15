# Question 2: Foundational - Framework Default Behaviors

## Question Details
- **Question Number**: 2
- **Difficulty Level**: Easy
- **Question Type**: True/False with Explanation
- **Learning Objective**: Recognize that different frameworks have different default initialization strategies
- **Estimated Time**: 3 minutes
- **Related Concepts**: PyTorch, MXNet, Jax/Flax, TensorFlow defaults

## Question
True or False: All deep learning frameworks (PyTorch, MXNet, Jax/Flax, TensorFlow) use identical default parameter initialization strategies.

**Explain your answer in 2-3 sentences. You do not need to recall the exact distribution parameters used by each framework — focus on whether the strategies are the same or different and why that matters.**

## Answer
**Correct Answer**: False

## Explanation
**False**: Different frameworks use different default initialization strategies for weights; they do not share a single common scheme. For example, some frameworks apply a fixed small uniform or normal distribution regardless of layer size, while others scale initialization based on fan-in or fan-in/fan-out (variants of Xavier/LeCun-style scaling), and yet others use Kaiming/He-style scaling. While many frameworks do set biases to zero by default, the weight initialization strategies vary significantly between frameworks. This means that code relying on default initialization is not automatically portable: the same architecture can start training from a meaningfully different parameter distribution depending on which framework is used, which matters for reproducibility.

## Reference
Framework-specific default initialization sections in D2L.ai parameter initialization chapter
