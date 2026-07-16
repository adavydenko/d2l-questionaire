# Parameters - Question 8

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 8: Advanced Parameter Analysis

**Question Type**: Synthesis/Analysis  
**Difficulty Level**: Hard  
**Learning Objective**: Analyze complex parameter relationships and their training implications  
**Estimated Time**: 25 minutes  

**Question Text**:
Consider a multi-task learning scenario with a shared backbone network and multiple task-specific heads. You want to implement **parameter sharing with runtime-configurable freezing**, defined as follows:

- **Frozen parameters**: `requires_grad = False`; not updated by the optimizer.
- **Fully-shared parameters**: `requires_grad = True`; updated at a single base learning rate shared across all tasks.
- **Task-specific parameters**: `requires_grad = True`; each task group may use a different learning rate.
- **Dynamic reconfiguration**: during training, a parameter's category can be changed (e.g. a frozen layer can be unfrozen) by calling an update method — this is what is meant by "dynamic control over sharing patterns."

Design an `AdaptiveMultiTaskModel` class that accepts a `backbone`, a dict of `task_heads`, and a `sharing_config` dict mapping `parameter_name -> category_string`. The class must provide:

1. A `_setup_parameter_groups()` method that reads `sharing_config` and sets `requires_grad` accordingly.
2. A `get_optimizer_groups(base_lr, task_lrs)` method that returns a list of optimizer parameter-group dicts.
3. An `update_sharing_pattern(new_config)` method that accepts a partial config dict and re-applies step 1 for the changed parameters only.

Analyze the computational cost of `update_sharing_pattern` and the memory cost of the overall strategy (parameter storage and gradient storage).

**Correct Answer**:

**Parameter Management Strategy Design**:

```python
class AdaptiveMultiTaskModel(nn.Module):
    def __init__(self, backbone, task_heads, sharing_config):
        super().__init__()
        self.backbone = backbone
        self.task_heads = nn.ModuleDict(task_heads)
        self.sharing_config = sharing_config
        self._setup_parameter_groups()
    
    def _setup_parameter_groups(self):
        self.param_groups = {
            'frozen': [],
            'fully_shared': [],
            'task_specific': {},
            'adaptive_shared': {}
        }
        
        for name, param in self.named_parameters():
            group = self.sharing_config.get(name, 'fully_shared')
            if group == 'frozen':
                param.requires_grad = False
                self.param_groups['frozen'].append((name, param))
            elif group == 'fully_shared':
                self.param_groups['fully_shared'].append((name, param))
            elif isinstance(group, str) and group.startswith('task_'):
                task_id = group.split('_')[1]
                if task_id not in self.param_groups['task_specific']:
                    self.param_groups['task_specific'][task_id] = []
                self.param_groups['task_specific'][task_id].append((name, param))
    
    def get_optimizer_groups(self, base_lr, task_lrs):
        optimizer_groups = []
        
        # Fully shared parameters
        if self.param_groups['fully_shared']:
            optimizer_groups.append({
                'params': [p for _, p in self.param_groups['fully_shared']],
                'lr': base_lr
            })
        
        # Task-specific parameters
        for task_id, params in self.param_groups['task_specific'].items():
            if params:
                optimizer_groups.append({
                    'params': [p for _, p in params],
                    'lr': task_lrs.get(task_id, base_lr)
                })
        
        return optimizer_groups
    
    def update_sharing_pattern(self, new_config):
        """Dynamically update parameter sharing during training"""
        for param_name, new_group in new_config.items():
            # Find parameter and update its group assignment
            for name, param in self.named_parameters():
                if name == param_name:
                    if new_group == 'frozen':
                        param.requires_grad = False
                    else:
                        param.requires_grad = True
                    break
        self.sharing_config.update(new_config)
        self._setup_parameter_groups()
```

**Computational Implications**:

1. **Forward Pass**: No significant overhead - standard parameter access
2. **Backward Pass**: Gradient computation scales with number of active (non-frozen) parameters
3. **Dynamic Updates**: Reconfiguring sharing patterns requires parameter group reconstruction (O(n) where n = number of parameters)

**Memory Implications**:

1. **Parameter Storage**: No duplication - shared parameters use same memory
2. **Gradient Storage**: Memory scales with number of non-frozen parameters
3. **Optimizer State**: Memory usage depends on optimizer type and number of parameter groups
4. **Metadata Overhead**: Parameter grouping dictionaries add minimal overhead

**Advanced Considerations**:
- **Gradient Scaling**: Different learning rates for different parameter groups
- **Regularization**: Group-specific regularization strategies
- **Convergence**: Shared parameters may converge at different rates than task-specific ones

**Detailed Explanation**:
This approach provides fine-grained control over parameter sharing while maintaining computational efficiency. The key insight is organizing parameters into logical groups that can be managed independently. Dynamic reconfiguration allows adaptation to changing requirements during training, such as gradually unfreezing layers or adjusting sharing patterns based on task performance.

**Related Concepts**: Multi-task learning, parameter grouping, dynamic optimization, memory management, gradient scaling

---
