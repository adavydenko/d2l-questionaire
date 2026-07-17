# HARNESS for: coding_15_debugging_pipeline.md (same folder)
# QUESTION-SHA256: 16f5b104633705d63121b9dfb9b18d8bd6ebb4db5079caa5eb289fe73ae87689
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying Question 15: Debugging Data Processing Pipeline

Testable claims:
1. Bug 1: transforms.Resize(224) only resizes the shortest side; (224,224) gives square output
2. Bug 2: torch.transpose swaps H/W, changes shape from (C,H,W) to (C,W,H); proper rotation maintains shape
3. Bug 3: torch.stack on mixed shapes raises an error
4. Bug 5: torch.tensor on string labels raises RuntimeError
5. Corrected code runs end-to-end: augment_data triples image count; shapes consistent
6. compute_statistics returns proper keys and tensor shapes
"""
import matplotlib
matplotlib.use('Agg')

import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from torchvision.transforms.functional import rotate
import os
import tempfile

torch.manual_seed(42)
np.random.seed(42)

# ---- Helper: create synthetic RGB images as PIL ----
def make_pil_image(width=256, height=200, color=(128, 64, 32)):
    """Create a synthetic PIL RGB image of given size."""
    arr = np.full((height, width, 3), color, dtype=np.uint8)
    return Image.fromarray(arr, mode='RGB')

# =============================================================================
# CLAIM 1: Resize(224) vs Resize((224,224))
# =============================================================================
print("=" * 60)
print("CLAIM 1: Resize behavior")

img_pil = make_pil_image(width=256, height=200)

# Buggy: scalar resize - resizes shortest side to 224
transform_buggy = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor()
])
out_buggy = transform_buggy(img_pil)
print(f"  transforms.Resize(224) on 256x200 image -> shape: {out_buggy.shape}")
print(f"  (C={out_buggy.shape[0]}, H={out_buggy.shape[1]}, W={out_buggy.shape[2]})")
print(f"  Height == Width? {out_buggy.shape[1] == out_buggy.shape[2]}")

# Fixed: tuple resize - always gives exact dimensions
transform_fixed = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])
out_fixed = transform_fixed(img_pil)
print(f"  transforms.Resize((224,224)) on 256x200 image -> shape: {out_fixed.shape}")
print(f"  Height == Width? {out_fixed.shape[1] == out_fixed.shape[2]}")
print(f"  CLAIM: scalar resize produces non-square output for non-square input: {out_buggy.shape[1] != out_buggy.shape[2]}")

# =============================================================================
# CLAIM 2: torch.transpose swaps H/W, changing shape
# =============================================================================
print()
print("=" * 60)
print("CLAIM 2: torch.transpose swaps H/W dimensions")

# Use a non-square tensor so shape change is obvious
img_tensor = out_fixed  # shape (3, 224, 224) - square, so let's use non-square
img_rect = out_buggy    # shape (3, H, W) where H != W
print(f"  Original rect tensor shape: {img_rect.shape}")
transposed = torch.transpose(img_rect, 1, 2)
print(f"  After torch.transpose(t, 1, 2): {transposed.shape}")
print(f"  CLAIM: transpose swaps H/W: original H={img_rect.shape[1]}, W={img_rect.shape[2]}; after H={transposed.shape[1]}, W={transposed.shape[2]}")

# Now test proper rotation with torchvision.transforms.functional.rotate
img_square = out_fixed  # (3, 224, 224)
rotated = rotate(img_square, angle=90)
print(f"  Original square tensor shape: {img_square.shape}")
print(f"  After rotate(t, 90): {rotated.shape}")
print(f"  CLAIM: proper rotation maintains (C,H,W) shape: {img_square.shape == rotated.shape}")

# =============================================================================
# CLAIM 3: torch.stack on mixed shapes raises RuntimeError
# =============================================================================
print()
print("=" * 60)
print("CLAIM 3: torch.stack fails on mixed shapes")

img_a = torch.zeros(3, 224, 224)  # square
img_b = torch.zeros(3, 224, 280)  # rectangular (after transpose on rect image)
try:
    stacked = torch.stack([img_a, img_b])
    print(f"  torch.stack([3,224,224], [3,224,280]) -> shape: {stacked.shape} (unexpected success)")
    print(f"  CLAIM: stack raises RuntimeError on mismatched shapes: FALSE")
except RuntimeError as e:
    print(f"  torch.stack on mixed shapes raises RuntimeError: {str(e)[:80]}")
    print(f"  CLAIM: stack raises RuntimeError on mismatched shapes: TRUE")

# =============================================================================
# CLAIM 5: torch.tensor on string labels raises TypeError/RuntimeError
# =============================================================================
print()
print("=" * 60)
print("CLAIM 5: torch.tensor on string labels fails")

string_labels = np.array(['cat', 'dog', 'bird'], dtype=object)
try:
    t = torch.tensor(string_labels)
    print(f"  torch.tensor on string labels -> {t} (unexpected success)")
    print(f"  CLAIM: raises error: FALSE")
except (RuntimeError, TypeError, ValueError) as e:
    print(f"  torch.tensor on string labels raises {type(e).__name__}: {str(e)[:80]}")
    print(f"  CLAIM: raises error on string labels: TRUE")

# Fix: convert to int first
int_labels = [0, 1, 2]
label_tensor_fixed = torch.tensor(int_labels, dtype=torch.long)
print(f"  Fixed: torch.tensor([0,1,2], dtype=torch.long) -> {label_tensor_fixed}")

# =============================================================================
# CLAIM: End-to-end corrected code
# Test augment_data triples count, compute_statistics returns expected keys
# =============================================================================
print()
print("=" * 60)
print("CLAIM: Corrected augment_data triples image count")

# Create sample normalized images (3, 224, 224) square
sample_images = [torch.randn(3, 224, 224) for _ in range(4)]
sample_labels = [0, 1, 0, 1]

def augment_data_fixed(images, labels):
    """Fixed augment_data using rotate() instead of transpose()."""
    augmented_images = []
    augmented_labels = []

    for i in range(len(images)):
        # Original
        augmented_images.append(images[i])
        augmented_labels.append(labels[i])

        # Horizontal flip
        flipped = torch.flip(images[i], dims=[2])
        augmented_images.append(flipped)
        augmented_labels.append(labels[i])

        # Proper rotation
        rotated_img = rotate(images[i], angle=90)
        augmented_images.append(rotated_img)
        augmented_labels.append(labels[i])

    return augmented_images, augmented_labels

aug_images, aug_labels = augment_data_fixed(sample_images, sample_labels)
print(f"  Input: {len(sample_images)} images")
print(f"  Output: {len(aug_images)} images")
print(f"  CLAIM: augment_data produces 3x images: {len(aug_images) == 3 * len(sample_images)}")
print(f"  All augmented shapes consistent: {len(set(str(img.shape) for img in aug_images)) == 1}")
print(f"  First aug shape: {aug_images[0].shape}")

# =============================================================================
# CLAIM: compute_statistics returns correct keys and shapes
# =============================================================================
print()
print("=" * 60)
print("CLAIM: compute_statistics returns expected keys and shapes")

def compute_statistics_fixed(images):
    """Corrected compute_statistics."""
    if len(images) == 0:
        return {}
    all_images = torch.stack(images)  # (N, C, H, W)
    return {
        'overall_mean': torch.mean(all_images).item(),
        'overall_std': torch.std(all_images).item(),
        'min_value': torch.min(all_images).item(),
        'max_value': torch.max(all_images).item(),
        'channel_means': torch.mean(all_images, dim=[0, 2, 3]),
        'channel_stds': torch.std(all_images, dim=[0, 2, 3])
    }

stats = compute_statistics_fixed(aug_images)
expected_keys = {'overall_mean', 'overall_std', 'min_value', 'max_value', 'channel_means', 'channel_stds'}
print(f"  Stats keys: {set(stats.keys())}")
print(f"  CLAIM: all expected keys present: {expected_keys == set(stats.keys())}")
print(f"  channel_means shape: {stats['channel_means'].shape} (expected: torch.Size([3]))")
print(f"  CLAIM: channel_means has 3 elements: {stats['channel_means'].shape == torch.Size([3])}")
print(f"  overall_mean: {stats['overall_mean']:.4f}")
print(f"  overall_std: {stats['overall_std']:.4f}")

# =============================================================================
# CLAIM: create_batches with dtype=torch.long produces correct label tensor
# =============================================================================
print()
print("=" * 60)
print("CLAIM: create_batches with dtype=torch.long works correctly")

def create_batches_fixed(images, labels, batch_size=4):
    """Fixed create_batches with dtype=torch.long."""
    batches = []
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i+batch_size]
        batch_labels = labels[i:i+batch_size]
        if len(batch_images) > 0:
            batch_tensor = torch.stack(batch_images)
            batch_labels_int = [int(l) for l in batch_labels]
            label_tensor = torch.tensor(batch_labels_int, dtype=torch.long)
            batches.append((batch_tensor, label_tensor))
    return batches

batches = create_batches_fixed(aug_images, aug_labels, batch_size=4)
print(f"  Number of batches: {len(batches)}")
print(f"  First batch images shape: {batches[0][0].shape}")
print(f"  First batch labels shape: {batches[0][1].shape}")
print(f"  First batch labels dtype: {batches[0][1].dtype}")
print(f"  CLAIM: label tensor dtype is torch.long: {batches[0][1].dtype == torch.long}")

print()
print("=" * 60)
print("ALL HARNESS CHECKS COMPLETE")
