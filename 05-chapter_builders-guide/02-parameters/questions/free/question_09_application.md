# Question 9 - Application (Medium)

## **Question Type:** Real-world Case Study
## **Difficulty Level:** Medium
## **Learning Objective:** Test ability to apply parameter management for model interpretation and analysis
## **Estimated Time:** 10 minutes

---

## **Question:**
You are working as a machine learning engineer at a company that has deployed a neural network for credit risk assessment. The model has been performing well, but the regulatory team requires you to provide insights about which features the model considers most important and how the model's internal representations have evolved during training.

**Model Architecture:**
```python
class CreditRiskModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_embedding = nn.Linear(50, 128)  # 50 input features
        self.hidden_1 = nn.Linear(128, 64)
        self.hidden_2 = nn.Linear(64, 32)
        self.risk_classifier = nn.Linear(32, 2)  # Binary: Low/High risk
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.feature_embedding(x))
        x = self.dropout(x)
        x = self.relu(self.hidden_1(x))
        x = self.dropout(x)
        x = self.relu(self.hidden_2(x))
        return self.risk_classifier(x)
```

**Your Tasks:**
1. Create a function to analyze feature importance based on the input layer weights
2. Implement a method to track parameter changes during training for stability analysis
3. Develop a function to extract and interpret the learned representations at each layer
4. Address the regulatory requirement for model interpretability using parameter analysis

---

## **Solution:**

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

class CreditRiskAnalyzer:
    def __init__(self, model, feature_names=None):
        self.model = model
        self.feature_names = feature_names or [f\"Feature_{i}\" for i in range(50)]
        self.training_history = []
    
    def analyze_feature_importance(self, top_k=10):
        \"\"\"
        Analyze feature importance based on input layer weights magnitude
        \"\"\"
        # Get the weights from the feature embedding layer
        embedding_weights = self.model.feature_embedding.weight.data  # Shape: [128, 50]
        
        # Calculate feature importance as mean absolute weight across all output neurons
        feature_importance = torch.mean(torch.abs(embedding_weights), dim=0)  # Shape: [50]
        
        # Get top-k important features
        top_indices = torch.topk(feature_importance, k=top_k).indices
        top_scores = feature_importance[top_indices]
        
        # Create interpretable results
        importance_analysis = {
            'feature_importance_scores': feature_importance.cpu().numpy(),
            'top_features': [
                {
                    'name': self.feature_names[idx],
                    'index': idx.item(),
                    'importance_score': score.item(),
                    'relative_importance': (score / feature_importance.max()).item()
                }
                for idx, score in zip(top_indices, top_scores)
            ],
            'importance_statistics': {
                'mean_importance': feature_importance.mean().item(),
                'std_importance': feature_importance.std().item(),
                'max_importance': feature_importance.max().item(),
                'min_importance': feature_importance.min().item()
            }
        }
        
        return importance_analysis
    
    def track_parameter_evolution(self, epoch, loss=None):
        \"\"\"
        Track parameter changes during training for stability analysis
        \"\"\"
        param_snapshot = {
            'epoch': epoch,
            'loss': loss,
            'parameter_norms': {},
            'gradient_norms': {},
            'parameter_stats': {}
        }
        
        for name, param in self.model.named_parameters():
            # Parameter norms
            param_snapshot['parameter_norms'][name] = param.data.norm().item()
            
            # Gradient norms (if available)
            if param.grad is not None:
                param_snapshot['gradient_norms'][name] = param.grad.norm().item()
            
            # Parameter statistics
            param_snapshot['parameter_stats'][name] = {
                'mean': param.data.mean().item(),
                'std': param.data.std().item(),
                'min': param.data.min().item(),
                'max': param.data.max().item()
            }
        
        self.training_history.append(param_snapshot)
        
        return param_snapshot
    
    def analyze_training_stability(self):
        \"\"\"
        Analyze parameter stability throughout training
        \"\"\"
        if len(self.training_history) < 2:
            return {\"error\": \"Insufficient training history for stability analysis\"}
        
        stability_analysis = {
            'parameter_drift': {},
            'gradient_stability': {},
            'convergence_indicators': {}
        }
        
        # Analyze parameter drift
        for param_name in self.training_history[0]['parameter_norms'].keys():
            norms = [snapshot['parameter_norms'][param_name] for snapshot in self.training_history]
            
            stability_analysis['parameter_drift'][param_name] = {
                'initial_norm': norms[0],
                'final_norm': norms[-1],
                'max_change': max(norms) - min(norms),
                'volatility': np.std(norms),
                'trend': 'increasing' if norms[-1] > norms[0] else 'decreasing'
            }
        
        # Analyze gradient stability
        for param_name in self.training_history[0]['gradient_norms'].keys():
            grad_norms = [
                snapshot['gradient_norms'].get(param_name, 0) 
                for snapshot in self.training_history 
                if snapshot['gradient_norms'].get(param_name) is not None
            ]
            
            if grad_norms:
                stability_analysis['gradient_stability'][param_name] = {
                    'mean_gradient_norm': np.mean(grad_norms),
                    'gradient_volatility': np.std(grad_norms),
                    'gradient_trend': 'stable' if np.std(grad_norms) < 0.1 else 'volatile'
                }
        
        return stability_analysis
    
    def extract_layer_representations(self, input_batch):
        \"\"\"
        Extract intermediate representations for interpretability
        \"\"\"
        representations = {}
        activations = {}
        
        def hook_fn(name):
            def hook(module, input, output):
                activations[name] = output.detach()
            return hook
        
        # Register hooks
        hooks = []
        hooks.append(self.model.feature_embedding.register_forward_hook(hook_fn('feature_embedding')))
        hooks.append(self.model.hidden_1.register_forward_hook(hook_fn('hidden_1')))
        hooks.append(self.model.hidden_2.register_forward_hook(hook_fn('hidden_2')))
        hooks.append(self.model.risk_classifier.register_forward_hook(hook_fn('risk_classifier')))
        
        # Forward pass
        with torch.no_grad():
            output = self.model(input_batch)
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        # Analyze representations
        for layer_name, activation in activations.items():
            representations[layer_name] = {
                'shape': list(activation.shape),
                'mean_activation': activation.mean().item(),
                'std_activation': activation.std().item(),
                'sparsity': (activation == 0).float().mean().item(),
                'activation_range': {
                    'min': activation.min().item(),
                    'max': activation.max().item()
                }
            }
        
        return representations, activations
    
    def generate_regulatory_report(self, sample_data):
        \"\"\"
        Generate comprehensive interpretability report for regulatory compliance
        \"\"\"
        # Feature importance analysis
        feature_analysis = self.analyze_feature_importance()
        
        # Training stability analysis
        stability_analysis = self.analyze_training_stability()
        
        # Representation analysis
        representations, _ = self.extract_layer_representations(sample_data)
        
        # Compile regulatory report
        report = {
            'model_summary': {
                'total_parameters': sum(p.numel() for p in self.model.parameters()),
                'trainable_parameters': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                'model_architecture': str(self.model)
            },
            'feature_importance': {
                'top_10_features': feature_analysis['top_features'][:10],
                'importance_distribution': feature_analysis['importance_statistics']
            },
            'model_stability': stability_analysis,
            'layer_analysis': representations,
            'interpretability_summary': {
                'primary_risk_factors': [f['name'] for f in feature_analysis['top_features'][:5]],
                'model_complexity': 'High' if sum(p.numel() for p in self.model.parameters()) > 100000 else 'Medium',
                'training_stability': 'Stable' if len(self.training_history) > 0 else 'Unknown'
            }
        }
        
        return report

# Example usage:
def demonstrate_credit_risk_analysis():
    # Create model and analyzer
    model = CreditRiskModel()
    analyzer = CreditRiskAnalyzer(model, feature_names=[f\"Credit_Feature_{i}\" for i in range(50)])
    
    # Simulate some training history
    for epoch in range(10):
        # Simulate training step
        dummy_loss = 1.0 - epoch * 0.1  # Decreasing loss
        analyzer.track_parameter_evolution(epoch, dummy_loss)
    
    # Generate sample data for analysis
    sample_data = torch.randn(32, 50)  # Batch of 32 samples
    
    # Generate regulatory report
    report = analyzer.generate_regulatory_report(sample_data)
    
    print(\"=== REGULATORY COMPLIANCE REPORT ===\\n\")
    print(f\"Total Parameters: {report['model_summary']['total_parameters']:,}\")
    print(f\"Model Complexity: {report['interpretability_summary']['model_complexity']}\")
    print(f\"\\nTop 5 Risk Factors:\")
    for i, feature in enumerate(report['feature_importance']['top_10_features'][:5], 1):
        print(f\"  {i}. {feature['name']}: {feature['relative_importance']:.3f}\")
    
    return report

# Run demonstration
# report = demonstrate_credit_risk_analysis()
```

## **Key Features for Regulatory Compliance:**

1. **Feature Importance Analysis:** Identifies which input features have the strongest influence on model decisions
2. **Training Stability Monitoring:** Tracks parameter evolution to ensure model convergence and stability  
3. **Layer Representation Analysis:** Provides insights into how information flows through the network
4. **Comprehensive Reporting:** Generates structured reports suitable for regulatory review

## **Regulatory Benefits:**
- **Transparency:** Clear understanding of model decision factors
- **Stability Assurance:** Evidence of consistent training behavior
- **Risk Assessment:** Identification of key risk factors
- **Audit Trail:** Systematic tracking of model development

---

## **Related Concepts:**
- Model interpretability in finance
- Regulatory compliance for ML models
- Feature importance analysis  
- Training monitoring and diagnostics