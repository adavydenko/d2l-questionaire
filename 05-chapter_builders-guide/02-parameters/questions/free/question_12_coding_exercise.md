# Question 12 - Coding Exercise (Basic to Hard)

## **Question Type:** Practical Coding Challenge with Progressive Difficulty
## **Difficulty Level:** Basic to Hard (Multi-part)
## **Learning Objective:** Test practical implementation skills and deep understanding of parameter management concepts
## **Estimated Time:** 40 minutes (Parts A + B); Part C is an optional bonus with no fixed time limit.

**Scope note:** Advanced coding question spanning forward hooks, dynamic parameter registration, gradient-hook internals, and lifecycle management — topics that go beyond the parameter access and sharing material introduced in this chapter. Parts A and B are suitable for a timed exam; Part C is intended as bonus/project work rather than a timed exam item.

---

## **Question:**
You are implementing a custom neural network layer called `AdaptiveSharedLayer` that demonstrates advanced parameter management concepts. This layer should showcase parameter sharing, dynamic parameter creation, and sophisticated parameter analysis capabilities.

**Requirements:**

### **Part A (Basic - 5 minutes):** Parameter Access and Manipulation
Create a function that takes any PyTorch model and returns a comprehensive parameter report.

### **Part B (Medium - 8 minutes):** Implement Parameter Sharing
Implement the `AdaptiveSharedLayer` that can share parameters between multiple sub-layers based on configuration.

### **Part C (optional bonus):** Advanced Parameter Management
Extend your implementation to support dynamic parameter creation, gradient analysis, and parameter lifecycle management. This part is out of scope for timed exam conditions and is intended as bonus/project work drawing on hook internals and dynamic parameter registration beyond what this chapter covers.

---

## **Solution:**

### **Part A: Basic Parameter Analysis**

```python
import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Any

def analyze_model_parameters(model: nn.Module) -> Dict[str, Any]:
    """
    Comprehensive parameter analysis for any PyTorch model
    
    Args:
        model: PyTorch model to analyze
        
    Returns:
        Dictionary with detailed parameter information
    """
    
    analysis = {
        'total_parameters': 0,
        'trainable_parameters': 0,
        'frozen_parameters': 0,
        'parameter_details': [],
        'layer_summary': {},
        'parameter_statistics': {},
        'gradient_status': {},
        'memory_usage': {}
    }
    
    # Collect parameter information
    for name, param in model.named_parameters():
        param_info = {
            'name': name,
            'shape': list(param.shape),
            'num_elements': param.numel(),
            'dtype': str(param.dtype),
            'device': str(param.device),
            'requires_grad': param.requires_grad,
            'has_gradient': param.grad is not None,
            'gradient_norm': param.grad.norm().item() if param.grad is not None else None
        }
        
        analysis['parameter_details'].append(param_info)
        analysis['total_parameters'] += param.numel()
        
        if param.requires_grad:
            analysis['trainable_parameters'] += param.numel()
        else:
            analysis['frozen_parameters'] += param.numel()
    
    # Layer-wise summary
    layer_stats = defaultdict(lambda: {'params': 0, 'trainable': 0})
    for param_info in analysis['parameter_details']:
        layer_name = param_info['name'].split('.')[0]
        layer_stats[layer_name]['params'] += param_info['num_elements']
        if param_info['requires_grad']:
            layer_stats[layer_name]['trainable'] += param_info['num_elements']
    
    analysis['layer_summary'] = dict(layer_stats)
    
    # Parameter statistics
    all_params = [p for p in model.parameters()]
    if all_params:
        concatenated = torch.cat([p.flatten() for p in all_params])
        analysis['parameter_statistics'] = {
            'mean': concatenated.mean().item(),
            'std': concatenated.std().item(),
            'min': concatenated.min().item(),
            'max': concatenated.max().item(),
            'abs_mean': concatenated.abs().mean().item()
        }
    
    # Memory usage estimation
    analysis['memory_usage'] = {
        'parameters_mb': sum(p.element_size() * p.numel() for p in model.parameters()) / (1024**2),
        'gradients_mb': sum(
            p.grad.element_size() * p.grad.numel() if p.grad is not None else 0 
            for p in model.parameters()
        ) / (1024**2)
    }
    
    return analysis

# Test function for Part A
def test_parameter_analysis():
    """Test the parameter analysis function"""
    
    # Create a simple test model
    test_model = nn.Sequential(
        nn.Linear(100, 50),
        nn.ReLU(),
        nn.Linear(50, 25),
        nn.ReLU(),
        nn.Linear(25, 10)
    )
    
    # Analyze the model
    analysis = analyze_model_parameters(test_model)
    
    print("=== MODEL PARAMETER ANALYSIS ===")
    print(f"Total parameters: {analysis['total_parameters']:,}")
    print(f"Trainable parameters: {analysis['trainable_parameters']:,}")
    print(f"Memory usage (parameters): {analysis['memory_usage']['parameters_mb']:.2f} MB")
    
    print("\nLayer-wise summary:")
    for layer, stats in analysis['layer_summary'].items():
        print(f"  {layer}: {stats['params']:,} parameters ({stats['trainable']:,} trainable)")
    
    return analysis

# Uncomment to test Part A
# test_parameter_analysis()
```

### **Part B: Adaptive Shared Layer Implementation**

```python
class AdaptiveSharedLayer(nn.Module):
    """
    Neural network layer with intelligent parameter sharing capabilities
    """
    
    def __init__(self, input_size: int, output_size: int, num_sublayers: int = 3, 
                 sharing_strategy: str = 'full', activation: str = 'relu'):
        """
        Initialize adaptive shared layer
        
        Args:
            input_size: Input dimension
            output_size: Output dimension  
            num_sublayers: Number of sub-layers to create
            sharing_strategy: 'full', 'partial', or 'none'
            activation: Activation function to use
        """
        super().__init__()
        
        self.input_size = input_size
        self.output_size = output_size
        self.num_sublayers = num_sublayers
        self.sharing_strategy = sharing_strategy
        
        # Create shared and individual parameters based on strategy
        self._create_parameters()
        
        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        else:
            self.activation = nn.Identity()
    
    def _create_parameters(self):
        """Create parameters based on sharing strategy"""
        
        if self.sharing_strategy == 'full':
            # All sublayers share the same parameters
            self.shared_weight = nn.Parameter(torch.randn(self.output_size, self.input_size))
            self.shared_bias = nn.Parameter(torch.zeros(self.output_size))
            
            # Store references for easy access
            self.sublayer_weights = [self.shared_weight] * self.num_sublayers
            self.sublayer_biases = [self.shared_bias] * self.num_sublayers
            
        elif self.sharing_strategy == 'partial':
            # Some parameters shared, some individual
            self.shared_weight = nn.Parameter(torch.randn(self.output_size, self.input_size))
            
            # Individual biases for each sublayer
            self.individual_biases = nn.ParameterList([
                nn.Parameter(torch.zeros(self.output_size)) 
                for _ in range(self.num_sublayers)
            ])
            
            self.sublayer_weights = [self.shared_weight] * self.num_sublayers
            self.sublayer_biases = list(self.individual_biases)
            
        elif self.sharing_strategy == 'none':
            # Each sublayer has its own parameters
            self.individual_weights = nn.ParameterList([
                nn.Parameter(torch.randn(self.output_size, self.input_size))
                for _ in range(self.num_sublayers)
            ])
            self.individual_biases = nn.ParameterList([
                nn.Parameter(torch.zeros(self.output_size))
                for _ in range(self.num_sublayers)
            ])
            
            self.sublayer_weights = list(self.individual_weights)
            self.sublayer_biases = list(self.individual_biases)
        
        else:
            raise ValueError(f"Unknown sharing strategy: {self.sharing_strategy}")
    
    def forward(self, x: torch.Tensor, sublayer_idx: int = 0) -> torch.Tensor:
        """
        Forward pass through specified sublayer
        
        Args:
            x: Input tensor
            sublayer_idx: Which sublayer to use (0 to num_sublayers-1)
            
        Returns:
            Output tensor
        """
        if sublayer_idx >= self.num_sublayers:
            raise ValueError(f"Sublayer index {sublayer_idx} >= num_sublayers {self.num_sublayers}")
        
        # Get parameters for the specified sublayer
        weight = self.sublayer_weights[sublayer_idx]
        bias = self.sublayer_biases[sublayer_idx]
        
        # Linear transformation (matmul supports arbitrary batch dimensions)
        output = x @ weight.t() + bias
        
        # Apply activation
        return self.activation(output)
    
    def forward_all_sublayers(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Forward pass through all sublayers"""
        return [self.forward(x, i) for i in range(self.num_sublayers)]
    
    def get_sharing_info(self) -> Dict[str, Any]:
        """Get information about parameter sharing"""
        
        info = {
            'sharing_strategy': self.sharing_strategy,
            'num_sublayers': self.num_sublayers,
            'total_parameters': sum(p.numel() for p in self.parameters()),
            'shared_parameters': 0,
            'individual_parameters': 0,
            'memory_efficiency': 0.0
        }
        
        if self.sharing_strategy == 'full':
            shared_params = self.shared_weight.numel() + self.shared_bias.numel()
            info['shared_parameters'] = shared_params
            # Calculate what the memory would be without sharing
            unshared_params = shared_params * self.num_sublayers
            info['memory_efficiency'] = 1.0 - (shared_params / unshared_params)
            
        elif self.sharing_strategy == 'partial':
            shared_params = self.shared_weight.numel()
            individual_params = sum(b.numel() for b in self.individual_biases)
            info['shared_parameters'] = shared_params
            info['individual_parameters'] = individual_params
            
            # Calculate efficiency
            total_with_sharing = shared_params + individual_params
            total_without_sharing = (shared_params + individual_params // self.num_sublayers) * self.num_sublayers
            info['memory_efficiency'] = 1.0 - (total_with_sharing / total_without_sharing)
            
        elif self.sharing_strategy == 'none':
            info['individual_parameters'] = sum(p.numel() for p in self.parameters())
            info['memory_efficiency'] = 0.0
        
        return info

# Test function for Part B
def test_adaptive_shared_layer():
    """Test the AdaptiveSharedLayer implementation"""
    
    print("=== TESTING ADAPTIVE SHARED LAYER ===")
    
    # Test different sharing strategies
    strategies = ['full', 'partial', 'none']
    input_size, output_size, num_sublayers = 10, 5, 3
    
    for strategy in strategies:
        print(f"\nTesting strategy: {strategy}")
        
        layer = AdaptiveSharedLayer(input_size, output_size, num_sublayers, strategy)
        
        # Test forward pass
        x = torch.randn(2, input_size)  # Batch of 2 samples
        
        # Single sublayer forward
        output_0 = layer.forward(x, 0)
        print(f"Output shape (sublayer 0): {output_0.shape}")
        
        # All sublayers forward
        all_outputs = layer.forward_all_sublayers(x)
        print(f"Number of outputs (all sublayers): {len(all_outputs)}")
        
        # Sharing info
        sharing_info = layer.get_sharing_info()
        print(f"Total parameters: {sharing_info['total_parameters']}")
        print(f"Memory efficiency: {sharing_info['memory_efficiency']:.2%}")
        
        # Verify parameter sharing works
        if strategy == 'full':
            # Modify shared parameter and verify it affects all sublayers
            original_weight = layer.shared_weight.clone()
            layer.shared_weight.data += 1.0
            
            # Check that all sublayers use the same modified weight
            assert torch.equal(layer.sublayer_weights[0], layer.sublayer_weights[1])
            assert torch.equal(layer.sublayer_weights[0], layer.sublayer_weights[2])
            print("✓ Parameter sharing verified")
            
            # Restore original weight
            layer.shared_weight.data = original_weight

# Uncomment to test Part B  
# test_adaptive_shared_layer()
```

### **Part C: Advanced Parameter Management**

```python
class AdvancedParameterManager:
    """
    Advanced parameter management system with lifecycle tracking and analysis
    """
    
    def __init__(self, model: nn.Module):
        self.model = model
        self.parameter_history = defaultdict(list)
        self.gradient_history = defaultdict(list)
        self.lifecycle_events = defaultdict(list)
        self.hooks = []
        
        # Register hooks for automatic tracking
        self._register_hooks()
    
    def _create_param_hook(self, name: str):
        """Create a gradient tracking hook for a named parameter"""
        def hook(grad):
            if grad is not None:
                self.gradient_history[name].append({
                    'timestamp': len(self.gradient_history[name]),
                    'norm': grad.norm().item(),
                    'mean': grad.mean().item(),
                    'std': grad.std().item()
                })
            return grad
        return hook
    
    def _register_hooks(self):
        """Register hooks to track parameter and gradient changes"""
        
        # Register backward hooks for gradient tracking
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                hook = param.register_hook(self._create_param_hook(name))
                self.hooks.append(hook)
    
    def snapshot_parameters(self, event_name: str = "snapshot"):
        """Take a snapshot of current parameter state"""
        
        snapshot = {
            'event': event_name,
            'timestamp': len(self.parameter_history),
            'parameters': {}
        }
        
        for name, param in self.model.named_parameters():
            snapshot['parameters'][name] = {
                'data_norm': param.data.norm().item(),
                'data_mean': param.data.mean().item(),
                'data_std': param.data.std().item(),
                'shape': list(param.shape),
                'requires_grad': param.requires_grad
            }
        
        # Store in history
        for name in snapshot['parameters']:
            self.parameter_history[name].append(snapshot['parameters'][name])
        
        # Record lifecycle event
        self.lifecycle_events['snapshots'].append({
            'event': event_name,
            'timestamp': snapshot['timestamp']
        })
        
        return snapshot
    
    def add_dynamic_parameter(self, name: str, shape: Tuple[int, ...], 
                             init_method: str = 'normal') -> nn.Parameter:
        """
        Dynamically add a new parameter to the model
        
        Args:
            name: Parameter name
            shape: Parameter shape
            init_method: Initialization method ('normal', 'xavier', 'zeros', 'ones')
            
        Returns:
            The created parameter
        """
        
        # Create parameter with specified initialization
        if init_method == 'normal':
            param_data = torch.randn(*shape)
        elif init_method == 'xavier':
            param_data = torch.empty(*shape)
            nn.init.xavier_uniform_(param_data)
        elif init_method == 'zeros':
            param_data = torch.zeros(*shape)
        elif init_method == 'ones':
            param_data = torch.ones(*shape)
        else:
            raise ValueError(f"Unknown initialization method: {init_method}")
        
        # Create parameter
        new_param = nn.Parameter(param_data)
        
        # Add to model
        setattr(self.model, name, new_param)
        
        # Register for tracking
        if new_param.requires_grad:
            hook = new_param.register_hook(self._create_param_hook(name))
            self.hooks.append(hook)
        
        # Record lifecycle event
        self.lifecycle_events['parameter_creation'].append({
            'name': name,
            'shape': shape,
            'init_method': init_method,
            'timestamp': len(self.lifecycle_events.get('parameter_creation', []))
        })
        
        return new_param
    
    def analyze_gradient_flow(self) -> Dict[str, Any]:
        """Analyze gradient flow patterns across parameters"""
        
        analysis = {
            'gradient_stats': {},
            'flow_health': {},
            'potential_issues': []
        }
        
        for name, grad_history in self.gradient_history.items():
            if not grad_history:
                continue
            
            norms = [entry['norm'] for entry in grad_history]
            means = [entry['mean'] for entry in grad_history]
            
            # Use linear regression slope for trend (robust to non-monotone sequences)
            n = len(norms)
            if n >= 2:
                xs = np.arange(n, dtype=float)
                slope = np.polyfit(xs, norms, 1)[0]
                trend = 'increasing' if slope > 0 else 'decreasing'
            else:
                trend = 'insufficient_data'
            
            analysis['gradient_stats'][name] = {
                'avg_norm': np.mean(norms),
                'norm_std': np.std(norms),
                'avg_mean': np.mean(means),
                'trend': trend,
                'stability': 'stable' if np.std(norms) < 0.1 else 'volatile'
            }
            
            # Detect potential issues
            if np.mean(norms) < 1e-6:
                analysis['potential_issues'].append(f"Vanishing gradients in {name}")
            elif np.mean(norms) > 10:
                analysis['potential_issues'].append(f"Exploding gradients in {name}")
            elif np.std(norms) > np.mean(norms):
                analysis['potential_issues'].append(f"Unstable gradients in {name}")
        
        return analysis
    
    def optimize_parameter_sharing(self) -> Dict[str, Any]:
        """
        Analyze parameters and suggest sharing opportunities
        """
        
        sharing_opportunities = {
            'identical_parameters': [],
            'similar_parameters': [],
            'potential_savings': 0
        }
        
        param_list = list(self.model.named_parameters())
        
        # Find identical parameters
        for i, (name1, param1) in enumerate(param_list):
            for name2, param2 in param_list[i+1:]:
                if param1.shape == param2.shape:
                    # Check if parameters are similar
                    diff = torch.abs(param1.data - param2.data).mean().item()
                    
                    if diff < 1e-6:
                        sharing_opportunities['identical_parameters'].append((name1, name2))
                        sharing_opportunities['potential_savings'] += param1.numel()
                    elif diff < 0.1:
                        sharing_opportunities['similar_parameters'].append({
                            'params': (name1, name2),
                            'difference': diff,
                            'potential_saving': param1.numel()
                        })
        
        return sharing_opportunities
    
    def generate_lifecycle_report(self) -> str:
        """Generate a comprehensive lifecycle report"""
        
        report = "=== PARAMETER LIFECYCLE REPORT ===\n\n"
        
        # Parameter creation events
        if 'parameter_creation' in self.lifecycle_events:
            report += "Dynamic Parameter Creation:\n"
            for event in self.lifecycle_events['parameter_creation']:
                report += f"  - {event['name']}: {event['shape']} ({event['init_method']})\n"
            report += "\n"
        
        # Gradient analysis
        grad_analysis = self.analyze_gradient_flow()
        if grad_analysis['potential_issues']:
            report += "Gradient Flow Issues:\n"
            for issue in grad_analysis['potential_issues']:
                report += f"  - {issue}\n"
            report += "\n"
        
        # Sharing opportunities
        sharing_analysis = self.optimize_parameter_sharing()
        if sharing_analysis['identical_parameters']:
            report += "Parameter Sharing Opportunities:\n"
            for pair in sharing_analysis['identical_parameters']:
                report += f"  - {pair[0]} ↔ {pair[1]}\n"
            report += f"  Potential memory savings: {sharing_analysis['potential_savings']:,} parameters\n\n"
        
        return report
    
    def cleanup(self):
        """Remove all hooks and clean up resources"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

# Comprehensive test for all parts
def comprehensive_test():
    """Test all parts of the implementation together"""
    
    print("=== COMPREHENSIVE PARAMETER MANAGEMENT TEST ===")
    
    # Create a model with the adaptive shared layer
    model = nn.Sequential(
        nn.Linear(20, 15),
        AdaptiveSharedLayer(15, 10, num_sublayers=2, sharing_strategy='partial'),
        nn.ReLU(),
        nn.Linear(10, 5)
    )
    
    # Initialize parameter manager
    param_manager = AdvancedParameterManager(model)
    
    # Take initial snapshot
    param_manager.snapshot_parameters("initial")
    
    # Simulate some training steps
    x = torch.randn(4, 20)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    for epoch in range(5):
        # Forward pass through the adaptive layer
        h1 = model[0](x)
        
        # Use adaptive shared layer  
        adaptive_layer = model[1]
        h2_list = adaptive_layer.forward_all_sublayers(h1)
        h2 = torch.mean(torch.stack(h2_list), dim=0)  # Average outputs
        
        h3 = model[2](h2)
        output = model[3](h3)
        
        # Compute loss and backprop
        target = torch.randn_like(output)
        loss = criterion(output, target)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 2 == 0:
            param_manager.snapshot_parameters(f"epoch_{epoch}")
    
    # Add a dynamic parameter
    dynamic_param = param_manager.add_dynamic_parameter("custom_weight", (5, 3), "xavier")
    
    # Generate comprehensive analysis
    print("\n" + param_manager.generate_lifecycle_report())
    
    # Analyze the adaptive layer specifically
    adaptive_layer = model[1]
    sharing_info = adaptive_layer.get_sharing_info()
    print(f"Adaptive layer memory efficiency: {sharing_info['memory_efficiency']:.2%}")
    
    # Analyze overall model
    model_analysis = analyze_model_parameters(model)
    print(f"Total model parameters: {model_analysis['total_parameters']:,}")
    print(f"Model memory usage: {model_analysis['memory_usage']['parameters_mb']:.2f} MB")
    
    # Cleanup
    param_manager.cleanup()
    
    return model, param_manager

# Uncomment to run comprehensive test
# comprehensive_test()
```

## **Expected Output and Verification:**

**Part A Verification:**
- Function should correctly count parameters
- Should handle models with frozen parameters
- Should provide memory usage estimates

**Part B Verification:**
- `AdaptiveSharedLayer` with 'full' sharing should have fewer parameters than 'none'
- Parameter modifications should affect all shared instances
- Forward pass should work correctly for all sublayers

**Part C Verification:**
- Parameter manager should track gradient history
- Dynamic parameter addition should work
- Lifecycle reports should show meaningful insights

## **Grading Criteria:**

1. **Correctness (40%):** Code runs without errors and produces expected results
2. **Parameter Management Understanding (30%):** Proper use of parameter access, sharing, and manipulation
3. **Code Quality (20%):** Clean, well-documented, and efficient implementation  
4. **Advanced Features (10%):** Creative use of advanced concepts like hooks, dynamic parameters, and analysis

---

## **Related Concepts:**
- PyTorch parameter system internals
- Memory optimization techniques
- Gradient flow analysis
- Dynamic model modification
- Parameter lifecycle management