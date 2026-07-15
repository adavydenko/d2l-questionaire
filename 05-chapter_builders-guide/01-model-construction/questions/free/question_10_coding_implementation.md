# Question 10: Coding Question (Implementation)

## Question Details
- **Question Number**: 10
- **Type**: Implementation Task
- **Difficulty Level**: Medium-Hard
- **Learning Objective**: Test ability to implement complex custom modules with advanced features
- **Estimated Time**: 12 minutes

## Question

Implement a **ResidualBlock** module and a **CustomResNet** that demonstrates advanced module composition concepts from the chapter. Your implementation should include:

**Requirements:**
1. **ResidualBlock** with skip connections and optional downsampling
2. **CustomResNet** that uses multiple ResidualBlocks
3. **Parameter sharing** between some components (e.g. a shared `nn.Conv2d(256, 256, 1)` applied conditionally)
4. **Conditional computation** in the forward pass (e.g. apply the shared conv only when spatial dimensions exceed a threshold)
5. **Proper parameter registration** and weight initialization (Kaiming for conv layers, Xavier for linear layers)

**Specifications:**
- ResidualBlock: two `nn.Conv2d` + `nn.BatchNorm2d` layers; skip connection uses a 1x1 conv + BN when `stride != 1` or channel dimensions differ
- CustomResNet: initial conv (3→64, 7x7, stride 2) + BN + MaxPool; three `_make_layer` stages (64→64 stride 1, 64→128 stride 2, 128→256 stride 2, each with 2 blocks); `nn.AdaptiveAvgPool2d((1,1))`; `nn.Linear(256, num_classes)` classifier
- Note: use standard `nn.Linear` (not `nn.LazyLinear`) for the classifier head; `nn.AdaptiveAvgPool2d` already handles variable spatial input sizes

**Template to complete:**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # TODO: Implement residual block with proper parameter registration
        pass
    
    def forward(self, x):
        # TODO: Implement forward pass with skip connection
        pass

class CustomResNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # TODO: Implement custom ResNet architecture
        pass
    
    def forward(self, x):
        # TODO: Implement forward pass with conditional computation
        pass

# Test your implementation
if __name__ == "__main__":
    # Test with different input sizes
    model = CustomResNet(num_classes=10)
    
    # Test input
    x = torch.randn(4, 3, 32, 32)  # Batch of 4 RGB images
    output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")
```

## Answer

### Complete Implementation:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        
        # Main path: two convolutional layers with batch norm
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Skip connection: handle dimension mismatches
        self.skip_connection = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip_connection = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        # Main path
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Skip connection
        residual = self.skip_connection(residual)
        
        # Add skip connection and apply final activation
        out += residual
        out = F.relu(out)
        
        return out

class CustomResNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        
        # Initial convolution layer
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # ResNet layers with different configurations
        self.layer1 = self._make_layer(64, 64, 2, stride=1)   # 2 blocks
        self.layer2 = self._make_layer(64, 128, 2, stride=2)  # 2 blocks, downsample
        self.layer3 = self._make_layer(128, 256, 2, stride=2) # 2 blocks, downsample
        
        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)
        
        # Shared component for demonstration (parameter sharing)
        self.shared_conv = nn.Conv2d(256, 256, kernel_size=1)
        
        # Initialize weights properly
        self._initialize_weights()
    
    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        """Helper method to create a sequence of residual blocks"""
        layers = []
        
        # First block may have stride > 1 for downsampling
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        
        # Subsequent blocks have stride = 1
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, 1))
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Proper weight initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        # Initial convolution and pooling
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.maxpool(x)
        
        # ResNet layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        # Conditional computation: apply shared conv if feature maps are large enough
        if x.size(2) > 2 and x.size(3) > 2:  # height > 2 and width > 2
            x = self.shared_conv(x)  # Parameter sharing demonstration
            x = F.relu(x)
        
        # Global average pooling
        x = self.avgpool(x)
        x = torch.flatten(x, 1)  # Flatten for classifier
        
        # Final classifier
        x = self.fc(x)
        
        return x

# Extended implementation with more advanced features
class AdvancedCustomResNet(nn.Module):
    """Advanced version demonstrating more complex concepts"""
    
    def __init__(self, num_classes=10, use_attention=True):
        super().__init__()
        
        self.use_attention = use_attention
        
        # Basic ResNet components
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # ResNet layers
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        
        # Advanced features
        if self.use_attention:
            self.attention = nn.MultiheadAttention(256, num_heads=8, batch_first=True)
        
        # Multiple shared components (parameter sharing)
        self.shared_projection = nn.Linear(256, 256)
        
        # Adaptive components
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
        
        # Constant parameters (non-trainable)
        self.register_buffer('feature_scale', torch.tensor(1.0))
        
        self._initialize_weights()
    
    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        """Create residual layer"""
        layers = [ResidualBlock(in_channels, out_channels, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, 1))
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Xavier/Kaiming initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # Initial processing
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.maxpool(x)
        
        # ResNet backbone
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        # Apply feature scaling (constant parameter)
        x = x * self.feature_scale
        
        # Conditional attention mechanism
        if self.use_attention and x.size(2) > 1:
            # Reshape for attention: (B, C, H, W) -> (B, H*W, C)
            B, C, H, W = x.shape
            x_flat = x.view(B, C, H*W).transpose(1, 2)  # (B, H*W, C)
            
            # Self-attention
            attended, _ = self.attention(x_flat, x_flat, x_flat)
            
            # Reshape back and add residual connection
            attended = attended.transpose(1, 2).view(B, C, H, W)
            x = x + attended  # Residual connection
        
        # Global pooling
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        
        # Shared projection (parameter sharing demonstration)
        x = self.shared_projection(x)
        x = F.relu(x)
        
        # Final classification
        x = self.classifier(x)
        
        return x

# Test implementations
if __name__ == "__main__":
    print("Testing Basic CustomResNet:")
    model = CustomResNet(num_classes=10)
    x = torch.randn(4, 3, 32, 32)
    output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\nTesting Advanced CustomResNet:")
    advanced_model = AdvancedCustomResNet(num_classes=10, use_attention=True)
    output_adv = advanced_model(x)
    
    print(f"Advanced output shape: {output_adv.shape}")
    print(f"Advanced model parameters: {sum(p.numel() for p in advanced_model.parameters()):,}")
    
    # Test gradient flow
    loss = output.sum()
    loss.backward()
    
    # Check if gradients exist
    print("\nGradient check (first few parameters):")
    for name, param in list(model.named_parameters())[:3]:
        if param.grad is not None:
            print(f"{name}: gradient norm = {param.grad.norm().item():.4f}")
        else:
            print(f"{name}: No gradient!")
```

### Key Implementation Features:

#### **1. Proper Parameter Registration**:
- All layers defined as instance attributes
- Uses `nn.Sequential` and `nn.ModuleList` appropriately
- Parameters automatically tracked by framework

#### **2. Skip Connections with Dimension Handling**:
```python
if stride != 1 or in_channels != out_channels:
    self.skip_connection = nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                 stride=stride, bias=False),
        nn.BatchNorm2d(out_channels)
    )
```

#### **3. Parameter Sharing**:
```python
self.shared_conv = nn.Conv2d(256, 256, kernel_size=1)
# Used multiple times in forward pass
```

#### **4. Conditional Computation**:
```python
if x.size(2) > 2 and x.size(3) > 2:
    x = self.shared_conv(x)
```

#### **5. Proper Initialization**:
```python
nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
nn.init.xavier_uniform_(m.weight)
```

#### **6. Variable Input Size Handling**:
- `nn.AdaptiveAvgPool2d((1, 1))` collapses any spatial size to a fixed 1x1 feature map before the classifier, so `nn.Linear(256, num_classes)` works for any input resolution without using `LazyLinear`

## Related Concepts
- ResNet architecture principles
- Skip connections and gradient flow
- Parameter sharing strategies
- Conditional neural networks
- Advanced initialization techniques
- Attention mechanisms in CNNs

## Real-world Application
This implementation pattern is fundamental for:
- **Research**: Developing novel architectures with complex connectivity
- **Transfer Learning**: Building models that can adapt to different input sizes
- **Production**: Creating efficient models with parameter sharing
- **Optimization**: Implementing architectures that can handle variable computation paths
- **Educational**: Understanding modern deep learning architecture design principles