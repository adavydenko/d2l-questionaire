# Parameters - Question 10

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 10: Coding Exercise - Custom Parameter Management System

**Question Type**: Coding Exercise  
**Difficulty Level**: Coding Exercise  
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

**Solution Framework**:

```python
import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict, deque
import psutil
import gc

class ParameterMonitor:
    def __init__(self, model, history_length=100, gradient_threshold=1e-7):
        self.model = model
        self.history_length = history_length
        self.gradient_threshold = gradient_threshold
        
        # Statistics storage
        self.param_stats = defaultdict(lambda: {
            'weight_mean': deque(maxlen=history_length),
            'weight_std': deque(maxlen=history_length),
            'weight_min': deque(maxlen=history_length),
            'weight_max': deque(maxlen=history_length),
            'grad_mean': deque(maxlen=history_length),
            'grad_std': deque(maxlen=history_length),
            'grad_norm': deque(maxlen=history_length),
            'update_ratio': deque(maxlen=history_length)
        })
        
        self.global_stats = {
            'total_params': self._count_parameters(),
            'trainable_params': self._count_trainable_parameters(),
            'memory_usage': deque(maxlen=history_length),
            'gradient_norm': deque(maxlen=history_length)
        }
        
        # Issue tracking
        self.issues = defaultdict(list)
        
    def _count_parameters(self):
        return sum(p.numel() for p in self.model.parameters())
    
    def _count_trainable_parameters(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    def update_statistics(self, epoch, learning_rate):
        """Update all parameter statistics for current training step"""
        total_grad_norm = 0
        
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                # Parameter statistics
                weight_data = param.data
                grad_data = param.grad.data
                
                self.param_stats[name]['weight_mean'].append(weight_data.mean().item())
                self.param_stats[name]['weight_std'].append(weight_data.std().item())
                self.param_stats[name]['weight_min'].append(weight_data.min().item())
                self.param_stats[name]['weight_max'].append(weight_data.max().item())
                
                # Gradient statistics
                grad_mean = grad_data.mean().item()
                grad_std = grad_data.std().item()
                grad_norm = grad_data.norm().item()
                
                self.param_stats[name]['grad_mean'].append(grad_mean)
                self.param_stats[name]['grad_std'].append(grad_std)
                self.param_stats[name]['grad_norm'].append(grad_norm)
                
                # Update ratio (gradient step size relative to parameter magnitude)
                update_ratio = (learning_rate * grad_norm) / (weight_data.norm().item() + 1e-8)
                self.param_stats[name]['update_ratio'].append(update_ratio)
                
                total_grad_norm += grad_norm ** 2
        
        # Global gradient norm
        total_grad_norm = total_grad_norm ** 0.5
        self.global_stats['gradient_norm'].append(total_grad_norm)
        
        # Memory usage
        memory_mb = self._get_memory_usage()
        self.global_stats['memory_usage'].append(memory_mb)
        
        # Check for issues
        self._detect_issues(epoch)
    
    def _get_memory_usage(self):
        """Get current memory usage in MB"""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024**2
        else:
            process = psutil.Process()
            return process.memory_info().rss / 1024**2
    
    def _detect_issues(self, epoch):
        """Detect training issues based on statistics"""
        # Vanishing gradients
        small_grad_layers = []
        for name, stats in self.param_stats.items():
            if len(stats['grad_norm']) > 0:
                recent_grad_norm = np.mean(list(stats['grad_norm'])[-10:])
                if recent_grad_norm < self.gradient_threshold:
                    small_grad_layers.append(name)
        
        if small_grad_layers:
            self.issues['vanishing_gradients'].append({
                'epoch': epoch,
                'layers': small_grad_layers
            })
        
        # Exploding gradients
        large_grad_layers = []
        for name, stats in self.param_stats.items():
            if len(stats['grad_norm']) > 0:
                recent_grad_norm = np.mean(list(stats['grad_norm'])[-10:])
                if recent_grad_norm > 10.0:  # Threshold for exploding gradients
                    large_grad_layers.append(name)
        
        if large_grad_layers:
            self.issues['exploding_gradients'].append({
                'epoch': epoch,
                'layers': large_grad_layers
            })
        
        # Dead neurons (no gradient updates)
        dead_neurons = []
        for name, stats in self.param_stats.items():
            if len(stats['grad_norm']) >= 10:  # Check last 10 steps
                recent_grads = list(stats['grad_norm'])[-10:]
                if all(grad < 1e-8 for grad in recent_grads):
                    dead_neurons.append(name)
        
        if dead_neurons:
            self.issues['dead_neurons'].append({
                'epoch': epoch,
                'layers': dead_neurons
            })
    
    def get_health_report(self):
        """Generate comprehensive health report"""
        report = {
            'model_info': {
                'total_parameters': self.global_stats['total_params'],
                'trainable_parameters': self.global_stats['trainable_params'],
                'current_memory_mb': self._get_memory_usage()
            },
            'gradient_health': {},
            'parameter_health': {},
            'issues_detected': dict(self.issues),
            'recommendations': self._generate_recommendations()
        }
        
        # Gradient health summary
        if self.global_stats['gradient_norm']:
            recent_grad_norms = list(self.global_stats['gradient_norm'])[-20:]
            report['gradient_health'] = {
                'mean_gradient_norm': np.mean(recent_grad_norms),
                'std_gradient_norm': np.std(recent_grad_norms),
                'gradient_stability': np.std(recent_grad_norms) / (np.mean(recent_grad_norms) + 1e-8)
            }
        
        # Parameter health per layer
        for name, stats in self.param_stats.items():
            if len(stats['weight_mean']) > 0:
                report['parameter_health'][name] = {
                    'weight_stability': np.std(list(stats['weight_mean'])[-20:]),
                    'gradient_consistency': np.std(list(stats['grad_mean'])[-20:]),
                    'update_ratio_avg': np.mean(list(stats['update_ratio'])[-20:])
                }
        
        return report
    
    def _generate_recommendations(self):
        """Generate optimization recommendations based on detected issues"""
        recommendations = []
        
        # Check for vanishing gradients
        if 'vanishing_gradients' in self.issues and self.issues['vanishing_gradients']:
            recommendations.extend([
                "Consider using residual connections or skip connections",
                "Try gradient clipping to stabilize training",
                "Use a higher learning rate or learning rate scheduling",
                "Consider using ReLU or LeakyReLU activation functions"
            ])
        
        # Check for exploding gradients
        if 'exploding_gradients' in self.issues and self.issues['exploding_gradients']:
            recommendations.extend([
                "Implement gradient clipping (max_norm=1.0)",
                "Reduce learning rate",
                "Use batch normalization or layer normalization",
                "Consider using smaller model initialization"
            ])
        
        # Check for dead neurons
        if 'dead_neurons' in self.issues and self.issues['dead_neurons']:
            recommendations.extend([
                "Use LeakyReLU instead of ReLU to prevent dying neurons",
                "Reduce learning rate to prevent aggressive updates",
                "Consider using different weight initialization (Xavier/He)",
                "Add batch normalization before activation functions"
            ])
        
        # Memory optimization
        current_memory = self._get_memory_usage()
        if current_memory > 8000:  # > 8GB
            recommendations.extend([
                "Consider using gradient checkpointing to reduce memory",
                "Implement mixed precision training (FP16)",
                "Reduce batch size if possible",
                "Use parameter-efficient fine-tuning methods"
            ])
        
        return recommendations
    
    def plot_statistics(self):
        """Generate visualization plots for parameter statistics"""
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Global gradient norm
            if self.global_stats['gradient_norm']:
                axes[0, 0].plot(self.global_stats['gradient_norm'])
                axes[0, 0].set_title('Global Gradient Norm')
                axes[0, 0].set_xlabel('Training Step')
                axes[0, 0].set_ylabel('Gradient Norm')
            
            # Memory usage
            if self.global_stats['memory_usage']:
                axes[0, 1].plot(self.global_stats['memory_usage'])
                axes[0, 1].set_title('Memory Usage (MB)')
                axes[0, 1].set_xlabel('Training Step')
                axes[0, 1].set_ylabel('Memory (MB)')
            
            # Parameter weight distribution (first layer as example)
            first_layer = list(self.param_stats.keys())[0] if self.param_stats else None
            if first_layer and self.param_stats[first_layer]['weight_mean']:
                axes[1, 0].plot(self.param_stats[first_layer]['weight_mean'], label='Mean')
                axes[1, 0].plot(self.param_stats[first_layer]['weight_std'], label='Std')
                axes[1, 0].set_title(f'Weight Statistics: {first_layer}')
                axes[1, 0].set_xlabel('Training Step')
                axes[1, 0].legend()
            
            # Update ratios
            if first_layer and self.param_stats[first_layer]['update_ratio']:
                axes[1, 1].plot(self.param_stats[first_layer]['update_ratio'])
                axes[1, 1].set_title(f'Update Ratio: {first_layer}')
                axes[1, 1].set_xlabel('Training Step')
                axes[1, 1].set_ylabel('Update Ratio')
            
            plt.tight_layout()
            plt.savefig('parameter_monitoring_report.png', dpi=300, bbox_inches='tight')
            plt.close()
            
        except ImportError:
            print("Matplotlib not available for plotting")
    
    def save_report(self, filepath):
        """Save comprehensive report to file"""
        report = self.get_health_report()
        
        with open(filepath, 'w') as f:
            f.write("=== PARAMETER MONITORING REPORT ===\n\n")
            
            # Model info
            f.write("MODEL INFORMATION:\n")
            for key, value in report['model_info'].items():
                f.write(f"  {key}: {value:,}\n")
            f.write("\n")
            
            # Gradient health
            if report['gradient_health']:
                f.write("GRADIENT HEALTH:\n")
                for key, value in report['gradient_health'].items():
                    f.write(f"  {key}: {value:.6f}\n")
                f.write("\n")
            
            # Issues
            if report['issues_detected']:
                f.write("ISSUES DETECTED:\n")
                for issue_type, occurrences in report['issues_detected'].items():
                    f.write(f"  {issue_type}: {len(occurrences)} occurrences\n")
                    for occurrence in occurrences[-3:]:  # Show last 3
                        f.write(f"    Epoch {occurrence['epoch']}: {len(occurrence['layers'])} layers affected\n")
                f.write("\n")
            
            # Recommendations
            if report['recommendations']:
                f.write("RECOMMENDATIONS:\n")
                for rec in report['recommendations']:
                    f.write(f"  - {rec}\n")

# Example usage:
"""
# Initialize monitor
model = YourModel()
monitor = ParameterMonitor(model)

# During training loop
for epoch in range(num_epochs):
    for batch in dataloader:
        # Forward pass
        outputs = model(batch)
        loss = criterion(outputs, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update monitoring statistics
        monitor.update_statistics(epoch, learning_rate=0.001)
    
    # Generate report every 10 epochs
    if epoch % 10 == 0:
        health_report = monitor.get_health_report()
        print(f"Epoch {epoch} Health Report:")
        print(f"  Gradient Norm: {health_report['gradient_health']['mean_gradient_norm']:.6f}")
        print(f"  Issues: {len(health_report['issues_detected'])}")

# Final report
monitor.save_report('final_parameter_report.txt')
monitor.plot_statistics()
"""
```

**Key Implementation Features**:

1. **Statistics Tracking**: Comprehensive monitoring of weights, gradients, and memory usage
2. **Issue Detection**: Automated detection of vanishing/exploding gradients and dead neurons  
3. **Health Metrics**: Quantitative measures of training health and stability
4. **Recommendations**: Actionable suggestions based on detected patterns
5. **Visualization**: Plotting capabilities for visual analysis
6. **Reporting**: Detailed text reports for documentation

**Advanced Extensions**:
- Integration with tensorboard/wandb for real-time monitoring
- Automated hyperparameter adjustment based on detected issues
- Distributed training support for multi-GPU scenarios
- Custom thresholds and alerts for specific use cases

**Detailed Explanation**:
This implementation provides a production-ready parameter monitoring system that helps debug training issues and optimize model performance. The monitor tracks both local (per-parameter) and global statistics, detects common training pathologies, and provides actionable recommendations. The modular design allows easy extension for specific use cases and integration with existing training pipelines.

**Related Concepts**: Training monitoring, gradient analysis, memory optimization, automated debugging, statistical analysis

---

## Summary

This comprehensive question set covers all aspects of parameter management in deep learning, from basic access methods to advanced optimization strategies. The questions progress from foundational concepts to complex implementation challenges, ensuring students develop both theoretical understanding and practical skills in parameter management across different frameworks and scenarios.