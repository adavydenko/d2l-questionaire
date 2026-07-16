# Parameters - Question 10

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 10: Coding Exercise - Custom Parameter Management System

**Question Type**: Coding Exercise  
**Difficulty Level**: Hard  
**Learning Objective**: Implement a complete parameter management system with monitoring and optimization features  
**Estimated Time**: 45 minutes  

**Question Text**:
Implement a comprehensive `ParameterMonitor` class that tracks parameter statistics during training, detects potential issues (vanishing/exploding gradients, dead neurons), and provides optimization recommendations. Your implementation should include:

1. Parameter statistics tracking (mean, std, min, max for weights and gradients)
2. Gradient health monitoring (detect vanishing/exploding gradients)
3. Parameter update ratio analysis
4. Dead neuron detection
5. Memory usage tracking
6. Optimization recommendations based on collected statistics

**Starter Scaffold** (fill in every method body marked `# YOUR CODE HERE`):

```python
import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict, deque

class ParameterMonitor:
    def __init__(self, model, history_length=100, gradient_threshold=1e-7):
        self.model = model
        self.history_length = history_length
        self.gradient_threshold = gradient_threshold

        # Per-parameter history (deques auto-cap at history_length)
        self.param_stats = defaultdict(lambda: {
            'weight_mean': deque(maxlen=history_length),
            'weight_std':  deque(maxlen=history_length),
            'grad_norm':   deque(maxlen=history_length),
            'update_ratio': deque(maxlen=history_length),
        })

        self.global_stats = {
            'total_params':     self._count_parameters(),
            'trainable_params': self._count_trainable_parameters(),
            'gradient_norm':    deque(maxlen=history_length),
        }

        self.issues = defaultdict(list)

    def _count_parameters(self):
        # YOUR CODE HERE
        pass

    def _count_trainable_parameters(self):
        # YOUR CODE HERE
        pass

    def update_statistics(self, epoch, learning_rate):
        """
        Iterate over named parameters that have gradients.
        For each one, record weight mean/std, gradient norm, and update ratio
        (defined as lr * grad_norm / (weight_norm + 1e-8)).
        Also accumulate the global gradient norm (L2 norm across all parameters).
        Finally, call _detect_issues(epoch).
        """
        # YOUR CODE HERE
        pass

    def _detect_issues(self, epoch):
        """
        Using the last 10 entries of 'grad_norm' for each parameter:
        - Flag vanishing gradients if the average is below self.gradient_threshold.
        - Flag exploding gradients if the average exceeds 10.0.
        - Flag dead neurons if every one of the last 10 values is below 1e-8.
        Append findings to self.issues with keys 'vanishing_gradients',
        'exploding_gradients', and 'dead_neurons'. Each entry should be a dict
        with 'epoch' and 'layers' keys.
        """
        # YOUR CODE HERE
        pass

    def get_health_report(self):
        """
        Return a dict with keys:
          'model_info'       – total/trainable param counts
          'gradient_health'  – mean, std, and coefficient of variation of the
                               last 20 global gradient norms
          'issues_detected'  – copy of self.issues
          'recommendations'  – output of _generate_recommendations()
        """
        # YOUR CODE HERE
        pass

    def _generate_recommendations(self):
        """
        Return a list of actionable strings based on which issue types are
        present in self.issues. Consider at minimum: vanishing gradients,
        exploding gradients, dead neurons.
        """
        # YOUR CODE HERE
        pass
```

**Hints**:
- `model.named_parameters()` yields `(name, param)` pairs; check `param.requires_grad` and `param.grad is not None` before accessing gradient data.
- Use `.detach()` before calling `.item()` or numpy operations on tensors that are part of the computation graph.
- The global gradient norm is the square root of the sum of squared per-parameter gradient norms.
- For `_detect_issues`, guard against short histories (fewer than 10 entries) before slicing.

**Related Concepts**: Training monitoring, gradient analysis, memory optimization, automated debugging, statistical analysis

---

## Summary

This comprehensive question set covers all aspects of parameter management in deep learning, from basic access methods to advanced optimization strategies. The questions progress from foundational concepts to complex implementation challenges, ensuring students develop both theoretical understanding and practical skills in parameter management across different frameworks and scenarios.
