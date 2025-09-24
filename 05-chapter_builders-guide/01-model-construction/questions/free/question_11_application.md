# Question 11: Application Question

## Question Details
- **Question Number**: 11
- **Type**: Practical Implementation Scenario
- **Difficulty Level**: Medium
- **Learning Objective**: Test understanding of nested modules and complex architecture composition
- **Estimated Time**: 9 minutes

## Question

You are building a complex neural network for a computer vision task that requires multiple processing paths. Based on the chapter's examples of nested modules and the `chimera` network, design a modular architecture with the following requirements:

**Requirements:**
1. **Multi-path processing**: Two parallel branches that process input differently
2. **Nested modules**: Use custom modules within other custom modules
3. **Feature fusion**: Combine outputs from parallel branches
4. **Flexible design**: Easy to modify individual components

**Scenario**: Create a dual-branch network where:
- **Branch A**: Focuses on local features (smaller receptive field)
- **Branch B**: Focuses on global features (larger receptive field)  
- **Fusion Module**: Intelligently combines both feature types
- **Final Classifier**: Processes fused features for classification

**Template**:
```python
class LocalFeatureExtractor(nn.Module):
    # TODO: Implement local feature extraction
    pass

class GlobalFeatureExtractor(nn.Module):
    # TODO: Implement global feature extraction
    pass

class FeatureFusion(nn.Module):
    # TODO: Implement feature fusion strategy
    pass

class DualBranchNetwork(nn.Module):
    # TODO: Implement the complete dual-branch architecture
    pass
```

**Your task**: Implement all four classes and explain your design decisions.

## Answer

### Complete Implementation:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LocalFeatureExtractor(nn.Module):
    """Extracts local features using smaller kernels and deeper layers"""
    
    def __init__(self, input_channels=3, feature_dim=128):
        super().__init__()
        
        # Small kernel convolutions for local feature detection
        self.local_path = nn.Sequential(
            # Stage 1: Fine-grained feature detection
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 16x16 if input was 32x32
            
            # Stage 2: Local pattern recognition
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 8x8
            
            # Stage 3: Abstract local features
            nn.Conv2d(64, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True),
            
            nn.AdaptiveAvgPool2d((4, 4))  # Fixed spatial size
        )
        
    def forward(self, x):
        return self.local_path(x)

class GlobalFeatureExtractor(nn.Module):
    """Extracts global features using larger kernels and attention"""
    
    def __init__(self, input_channels=3, feature_dim=128):
        super().__init__()
        
        # Large kernel convolutions for global context
        self.global_conv = nn.Sequential(
            # Stage 1: Wide receptive field
            nn.Conv2d(input_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Stage 2: Even wider context
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Stage 3: Global feature aggregation
            nn.Conv2d(64, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True),
        )
        
        # Global average pooling branch for spatial attention
        self.global_pool_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(feature_dim, feature_dim // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim // 4, feature_dim, kernel_size=1),
            nn.Sigmoid()
        )
        
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        
    def forward(self, x):
        # Main global feature extraction
        features = self.global_conv(x)
        
        # Spatial attention mechanism
        attention = self.global_pool_branch(features)
        
        # Apply attention to features
        attended_features = features * attention
        
        # Ensure consistent spatial size
        output = self.adaptive_pool(attended_features)
        
        return output

class FeatureFusion(nn.Module):
    """Intelligently fuses local and global features"""
    
    def __init__(self, feature_dim=128, fusion_strategy='attention'):
        super().__init__()
        
        self.fusion_strategy = fusion_strategy
        self.feature_dim = feature_dim
        
        if fusion_strategy == 'attention':
            # Cross-attention fusion
            self.local_attention = nn.Sequential(
                nn.Conv2d(feature_dim * 2, feature_dim, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(feature_dim, feature_dim, kernel_size=1),
                nn.Sigmoid()
            )
            
            self.global_attention = nn.Sequential(
                nn.Conv2d(feature_dim * 2, feature_dim, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(feature_dim, feature_dim, kernel_size=1),
                nn.Sigmoid()
            )
            
        elif fusion_strategy == 'projection':
            # Projection-based fusion
            self.fusion_conv = nn.Sequential(
                nn.Conv2d(feature_dim * 2, feature_dim * 2, kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_dim * 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(feature_dim * 2, feature_dim, kernel_size=1),
                nn.BatchNorm2d(feature_dim),
                nn.ReLU(inplace=True)
            )
        
        # Final refinement
        self.refinement = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, local_features, global_features):
        # Ensure same spatial dimensions
        if local_features.shape != global_features.shape:
            # Resize if needed (shouldn't happen with our design)
            global_features = F.interpolate(
                global_features, size=local_features.shape[2:], 
                mode='bilinear', align_corners=False
            )
        
        if self.fusion_strategy == 'attention':
            # Concatenate for attention computation
            combined = torch.cat([local_features, global_features], dim=1)
            
            # Compute attention weights
            local_attention_weights = self.local_attention(combined)
            global_attention_weights = self.global_attention(combined)
            
            # Apply attention
            attended_local = local_features * local_attention_weights
            attended_global = global_features * global_attention_weights
            
            # Combine attended features
            fused = attended_local + attended_global
            
        elif self.fusion_strategy == 'projection':
            # Simple concatenation and projection
            combined = torch.cat([local_features, global_features], dim=1)
            fused = self.fusion_conv(combined)
            
        else:
            # Simple addition fallback
            fused = local_features + global_features
        
        # Final refinement
        refined = self.refinement(fused)
        
        return refined

class DualBranchNetwork(nn.Module):
    """Complete dual-branch network implementing the chimera pattern"""
    
    def __init__(self, input_channels=3, num_classes=10, feature_dim=128, 
                 fusion_strategy='attention'):
        super().__init__()
        
        # Nested modules following the chapter's pattern
        self.local_branch = LocalFeatureExtractor(input_channels, feature_dim)
        self.global_branch = GlobalFeatureExtractor(input_channels, feature_dim)
        self.fusion_module = FeatureFusion(feature_dim, fusion_strategy)
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(feature_dim // 2, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Proper weight initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        # Parallel processing - demonstrating the chapter's concepts
        local_features = self.local_branch(x)
        global_features = self.global_branch(x)
        
        # Feature fusion
        fused_features = self.fusion_module(local_features, global_features)
        
        # Classification
        output = self.classifier(fused_features)
        
        return output
    
    def get_feature_maps(self, x):
        """Utility method to inspect intermediate features"""
        with torch.no_grad():
            local_features = self.local_branch(x)
            global_features = self.global_branch(x)
            fused_features = self.fusion_module(local_features, global_features)
            
            return {
                'local': local_features,
                'global': global_features,
                'fused': fused_features
            }

# Example usage and testing
if __name__ == "__main__":
    # Test the complete architecture
    model = DualBranchNetwork(
        input_channels=3, 
        num_classes=10, 
        feature_dim=128, 
        fusion_strategy='attention'
    )
    
    # Test input
    x = torch.randn(4, 3, 32, 32)  # Batch of 4 RGB images
    
    # Forward pass
    output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Inspect feature maps
    features = model.get_feature_maps(x)
    for name, feature_map in features.items():
        print(f"{name} features shape: {feature_map.shape}")
    
    # Test different fusion strategies
    print("\nTesting different fusion strategies:")
    for strategy in ['attention', 'projection']:
        test_model = DualBranchNetwork(
            input_channels=3, num_classes=10, 
            feature_dim=64, fusion_strategy=strategy
        )
        test_output = test_model(x)
        params = sum(p.numel() for p in test_model.parameters())
        print(f"{strategy}: output {test_output.shape}, params {params:,}")
```

### Design Decision Explanations:

#### **1. Modular Architecture Design**:
- **Separation of Concerns**: Each module has a specific responsibility
- **Nested Composition**: Follows the chapter's `NestMLP` and `chimera` patterns
- **Reusability**: Individual modules can be used in other architectures

#### **2. Local vs Global Feature Extraction**:
- **Local Branch**: Uses small kernels (3x3) for fine-grained detail detection
- **Global Branch**: Uses larger kernels (7x7, 5x5) for broader context
- **Complementary Design**: Different receptive fields capture different information

#### **3. Feature Fusion Strategies**:
- **Attention-based**: Learns to weight local vs global features adaptively
- **Projection-based**: Simple concatenation and learned projection
- **Flexible Design**: Easy to experiment with different fusion approaches

#### **4. Architecture Benefits**:
```python
# Easy to modify individual components
model.local_branch = ImprovedLocalExtractor()  # Swap modules
model.fusion_module = NewFusionStrategy()      # Change fusion

# Easy to inspect intermediate results
features = model.get_feature_maps(input_data)
```

#### **5. Key Concepts Demonstrated**:
- **Nested Modules**: Custom modules containing other custom modules
- **Parameter Registration**: All components properly tracked
- **Parallel Processing**: Multiple branches processing same input
- **Feature Fusion**: Intelligent combination of different feature types
- **Flexible Design**: Easy modification and experimentation

### Alternative Simplified Version:

```python
class SimpleDualBranch(nn.Module):
    """Simplified version for educational purposes"""
    
    def __init__(self, num_classes=10):
        super().__init__()
        
        # Simple local path
        self.local_path = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        # Simple global path
        self.global_path = nn.Sequential(
            nn.Conv2d(3, 64, 7, padding=3),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        # Simple fusion
        self.fusion = nn.Conv2d(128, 64, 1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        local = self.local_path(x)
        global_feat = self.global_path(x)
        
        # Concatenate and fuse
        combined = torch.cat([local, global_feat], dim=1)
        fused = self.fusion(combined)
        
        return self.classifier(fused)
```

## Related Concepts
- Multi-branch neural network architectures
- Feature fusion techniques in computer vision
- Nested module composition patterns
- Attention mechanisms for feature weighting
- Modular design principles in deep learning
- Parallel processing in neural networks

## Real-world Application
This architecture pattern is used in:
- **Object Detection**: Combining local detail and global context (FPN, PANet)
- **Medical Imaging**: Multi-scale analysis for diagnosis
- **Autonomous Vehicles**: Local obstacle detection + global scene understanding
- **Recommendation Systems**: User-specific + global popularity signals
- **Natural Language Processing**: Local syntax + global semantics