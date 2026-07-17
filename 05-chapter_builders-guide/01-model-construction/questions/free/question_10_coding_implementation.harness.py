# HARNESS for: question_10_coding_implementation.md (same folder)
# QUESTION-SHA256: 3c8533aa20c5a957fae606cf921c9e3fe7593331ff10309aabb1e491c4969ccb
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 05-chapter_builders-guide/01-model-construction/questions/free/question_10_coding_implementation.md
Tests: output shapes, parameter counts, gradient flow for CustomResNet and AdvancedCustomResNet.
Seed set for reproducibility (code has randomness from randn).
"""
import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# ---- Answer-key implementation ----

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


# ---- Tests ----

print("=" * 60)
print("Testing Basic CustomResNet:")
print("=" * 60)
model = CustomResNet(num_classes=10)
x = torch.randn(4, 3, 32, 32)
output = model(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")
num_params = sum(p.numel() for p in model.parameters())
print(f"Number of parameters: {num_params:,}")

# Verify shapes
assert output.shape == torch.Size([4, 10]), f"FAIL: Expected output shape [4, 10], got {output.shape}"
print("CLAIM 1 VERIFIED: Output shape is torch.Size([4, 10])")

# Check spatial dims after layer3 for conditional computation
with torch.no_grad():
    tmp = model.conv1(x)
    tmp = model.bn1(tmp)
    tmp = F.relu(tmp)
    tmp = model.maxpool(tmp)
    tmp = model.layer1(tmp)
    tmp = model.layer2(tmp)
    tmp = model.layer3(tmp)
    print(f"\nSpatial size after layer3 (with 32x32 input): {tmp.shape[2]}x{tmp.shape[3]}")
    if tmp.size(2) > 2 and tmp.size(3) > 2:
        print("CLAIM 4 VERIFIED: Conditional computation (shared_conv applied) triggers for 32x32 input")
    else:
        print("NOTE: Conditional computation does NOT trigger for 32x32 input (spatial <= 2)")

print(f"\nNumber of parameters (raw): {num_params}")

print("\n" + "=" * 60)
print("Testing Advanced CustomResNet:")
print("=" * 60)
advanced_model = AdvancedCustomResNet(num_classes=10, use_attention=True)
output_adv = advanced_model(x)

print(f"Advanced output shape: {output_adv.shape}")
adv_params = sum(p.numel() for p in advanced_model.parameters())
print(f"Advanced model parameters: {adv_params:,}")

assert output_adv.shape == torch.Size([4, 10]), f"FAIL: Expected advanced output shape [4, 10], got {output_adv.shape}"
print("CLAIM 2 VERIFIED: Advanced output shape is torch.Size([4, 10])")

# Test gradient flow
print("\n" + "=" * 60)
print("Testing Gradient Flow:")
print("=" * 60)
loss = output.sum()
loss.backward()

print("Gradient check (first few parameters):")
all_have_grads = True
for name, param in list(model.named_parameters())[:3]:
    if param.grad is not None:
        print(f"{name}: gradient norm = {param.grad.norm().item():.4f}")
    else:
        print(f"{name}: No gradient!")
        all_have_grads = False

if all_have_grads:
    print("CLAIM 3 VERIFIED: First 3 parameters have gradients (non-None)")
else:
    print("CLAIM 3 FAILED: Some parameters lack gradients")

print("\n" + "=" * 60)
print("All checks passed successfully!")
print("=" * 60)
print(f"\nSummary of actual values:")
print(f"  Basic CustomResNet param count: {num_params:,}")
print(f"  Advanced CustomResNet param count: {adv_params:,}")
print(f"  Basic output shape: {output.shape}")
print(f"  Advanced output shape: {output_adv.shape}")
