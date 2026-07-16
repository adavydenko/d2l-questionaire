# Question 15: Debugging Data Processing Pipeline (Coding)

## Question Metadata
- **Question Number**: 15
- **Question Type**: Code Debugging and Fix
- **Difficulty Level**: Basic to Medium (Coding)
- **Learning Objective**: Test ability to identify and fix common errors in data manipulation, preprocessing, and tensor operations
- **Bloom's Taxonomy Level**: Apply/Analyze
- **Related Topics**: Data Manipulation (2.1), Data Preprocessing (2.2), Linear Algebra (2.3)
- **Estimated Time to Answer**: 15-20 minutes

## Question

### Scenario: Broken Data Processing Pipeline

A junior developer at your company has written a data processing pipeline for a computer vision project. The code is supposed to:

1. Load and preprocess image data
2. Normalize pixel values
3. Apply data augmentation
4. Create training batches
5. Compute basic statistics

However, the code contains **multiple errors** that prevent it from running correctly. Your task is to identify and fix all the bugs.

### Part A: Bug Identification and Fixing (70%)

**The Problematic Code:**

```python
import torch
import pandas as pd
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

class ImageDataProcessor:
    def __init__(self, data_path, image_size=224):
        self.data_path = data_path
        self.image_size = image_size
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        
    def load_data(self):
        # Load image paths and labels from CSV
        df = pd.read_csv(self.data_path)
        self.image_paths = df['image_path'].values
        self.labels = df['label'].values
        return len(self.image_paths)
    
    def preprocess_image(self, image_path):
        # Load and preprocess single image
        image = Image.open(image_path)
        
        # Convert to tensor and resize
        transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])
        
        processed_image = transform(image)
        return processed_image
    
    def augment_data(self, images, labels):
        # Apply random augmentations
        augmented_images = []
        augmented_labels = []
        
        for i in range(len(images)):
            # Original image
            augmented_images.append(images[i])
            augmented_labels.append(labels[i])
            
            # Horizontal flip
            flipped = torch.flip(images[i], [2])
            augmented_images.append(flipped)
            augmented_labels.append(labels[i])
            
            # Random rotation (simulate with transpose)
            rotated = torch.transpose(images[i], 1, 2)
            augmented_images.append(rotated)
            augmented_labels.append(labels[i])
        
        return augmented_images, augmented_labels
    
    def create_batches(self, images, labels, batch_size=32):
        # Create training batches
        batches = []
        
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i+batch_size]
            batch_labels = labels[i:i+batch_size]
            
            # Stack images into batch tensor
            batch_tensor = torch.stack(batch_images)
            label_tensor = torch.tensor(batch_labels)
            
            batches.append((batch_tensor, label_tensor))
        
        return batches
    
    def compute_statistics(self, images):
        # Compute dataset statistics
        all_images = torch.stack(images)
        
        # Mean across all pixels
        mean = torch.mean(all_images)
        
        # Standard deviation
        std = torch.std(all_images)
        
        # Min and max values
        min_val = torch.min(all_images)
        max_val = torch.max(all_images)
        
        # Per-channel statistics
        channel_means = torch.mean(all_images, dim=[0, 2, 3])
        channel_stds = torch.std(all_images, dim=[0, 2, 3])
        
        return {
            'overall_mean': mean,
            'overall_std': std,
            'min_value': min_val,
            'max_value': max_val,
            'channel_means': channel_means,
            'channel_stds': channel_stds
        }
    
    def process_dataset(self, batch_size=32):
        # Main processing pipeline
        print("Loading data...")
        num_images = self.load_data()
        
        print(f"Processing {num_images} images...")
        processed_images = []
        
        for path in self.image_paths:
            img = self.preprocess_image(path)
            processed_images.append(img)
        
        print("Augmenting data...")
        aug_images, aug_labels = self.augment_data(processed_images, self.labels)
        
        print("Computing statistics...")
        stats = self.compute_statistics(aug_images)
        
        print("Creating batches...")
        batches = self.create_batches(aug_images, aug_labels, batch_size)
        
        return batches, stats

# Usage example
if __name__ == "__main__":
    processor = ImageDataProcessor("train_data.csv")
    batches, statistics = processor.process_dataset()
    
    print(f"Number of batches: {len(batches)}")
    print(f"First batch shape: {batches[0][0].shape}")
    print(f"Dataset statistics: {statistics}")
```

**Your Tasks:**

1. **Identify ALL bugs** in the code above (there are at least 6 major issues)
2. **Provide the corrected code** with fixes for each bug
3. **Explain each fix** and why the original code was problematic
4. **Identify potential runtime errors** that might occur even with basic fixes

### Part B: Code Enhancement (30%)

After fixing the bugs, suggest **three improvements** that would make the code more robust and efficient. For each improvement:

1. **Describe the enhancement**
2. **Provide sample code** implementing the improvement
3. **Explain the benefits** in terms of the preliminary concepts covered

## Expected Answer

### Part A: Bug Identification and Fixes

**Bug 1: Resize Transform Issue**

*Problem*:
```python
transforms.Resize(self.image_size)  # Only resizes shortest side
```

*Fix*:
```python
transforms.Resize((self.image_size, self.image_size))  # Explicit tuple for both dimensions
```

*Explanation*: `Resize(224)` only resizes the shortest side to 224, maintaining aspect ratio. For consistent tensor shapes, need to specify both dimensions.

**Bug 2: Transpose vs Rotation**

*Problem*:
```python
rotated = torch.transpose(images[i], 1, 2)  # This swaps height/width, not rotation
```

*Fix*:
```python
# Remove this "rotation" or implement proper rotation
# Transpose changes tensor shape, breaking downstream operations
# If keeping, need to handle shape changes properly
```

*Explanation*: Transpose swaps dimensions, changing from (C,H,W) to (C,W,H). This breaks assumptions about tensor shapes and isn't a rotation.

**Bug 3: Tensor Shape Mismatch in Stacking**

*Problem*:
```python
# After transpose "rotation", images have different shapes
all_images = torch.stack(images)  # Will fail if shapes don't match
```

*Fix*:
```python
# Remove transpose augmentation or handle shape consistency
# OR: Use proper rotation that maintains shape
from torchvision.transforms.functional import rotate
rotated = rotate(images[i], angle=90)  # Proper rotation
```

**Bug 4: Memory Inefficiency**

*Problem*:
```python
# Loading all images into memory at once
processed_images = []
for path in self.image_paths:
    img = self.preprocess_image(path)
    processed_images.append(img)  # Could exhaust memory
```

*Fix*:
```python
def process_dataset(self, batch_size=32):
    # Process one batch at a time; never keep the whole dataset in memory.
    # Statistics are accumulated in a STREAMING fashion (running per-channel
    # sums and sums of squares) while each image is in memory anyway, so no
    # second pass over the data and no all_images list is needed.
    print("Loading data...")
    num_images = self.load_data()
    
    batches = []
    channel_sum = channel_sq_sum = None   # streaming stats accumulators
    pixels_per_channel = 0
    
    for i in range(0, num_images, batch_size):
        end_idx = min(i + batch_size, num_images)
        batch_images = []
        for j in range(i, end_idx):
            img = self.preprocess_image(self.image_paths[j], normalize=False)
            # ... update running sums from img, then normalize img for the batch
        # ... augment, stack, append to batches
    
    # Derive means/stds from the running sums (see full implementation below)
    return batches, stats
```

The complete corrected implementation of this pattern appears in the final solution at the end of Part A.

**Bug 5: Type Mismatch in Label Tensor Creation**

*Problem*:
```python
label_tensor = torch.tensor(batch_labels)  # No dtype specified
```

`self.labels` is a NumPy array of dtype `object` when the CSV contains string class names, and `torch.tensor()` will raise a `RuntimeError` because it cannot convert non-numeric values. Even with integer labels, omitting `dtype=torch.long` can cause shape or type errors in loss functions like `nn.CrossEntropyLoss`.

*Fix*:
```python
# Ensure labels are integers before creating a tensor
batch_labels_int = [int(l) for l in batch_labels]
label_tensor = torch.tensor(batch_labels_int, dtype=torch.long)
```

**Bug 6: Statistical Computation on Normalized Data**

*Problem*:
```python
# Computing statistics on already normalized data
# This gives statistics of normalized data, not original data
stats = self.compute_statistics(aug_images)
```

*Fix*:
```python
# Compute statistics before normalization OR
# Denormalize data before computing statistics OR
# Clearly document that statistics are for normalized data

# Better approach: Compute on unnormalized data
def preprocess_image(self, image_path, normalize=True):
    image = Image.open(image_path)
    
    transform_list = [
        transforms.Resize((self.image_size, self.image_size)),
        transforms.ToTensor()
    ]
    
    if normalize:
        transform_list.append(
            transforms.Normalize(mean=self.mean, std=self.std)
        )
    
    transform = transforms.Compose(transform_list)
    return transform(image)
```

**Complete Corrected Code:**

```python
import torch
import pandas as pd
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from torchvision.transforms.functional import rotate

class ImageDataProcessor:
    def __init__(self, data_path, image_size=224):
        self.data_path = data_path
        self.image_size = image_size
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        
    def load_data(self):
        df = pd.read_csv(self.data_path)
        self.image_paths = df['image_path'].values
        self.labels = df['label'].values
        return len(self.image_paths)
    
    def preprocess_image(self, image_path, normalize=True):
        image = Image.open(image_path)
        
        transform_list = [
            transforms.Resize((self.image_size, self.image_size)),  # Fixed: explicit tuple
            transforms.ToTensor()
        ]
        
        if normalize:
            transform_list.append(
                transforms.Normalize(mean=self.mean, std=self.std)
            )
        
        transform = transforms.Compose(transform_list)
        return transform(image)
    
    def augment_data(self, images, labels):
        augmented_images = []
        augmented_labels = []
        
        for i in range(len(images)):
            # Original image (already a normalized tensor)
            augmented_images.append(images[i])
            augmented_labels.append(labels[i])
            
            # Horizontal flip: torch.flip works directly on tensors; no re-normalize needed
            flipped = torch.flip(images[i], dims=[2])
            augmented_images.append(flipped)
            augmented_labels.append(labels[i])
            
            # Proper 90-degree rotation using torchvision functional (maintains C,H,W shape)
            rotated = rotate(images[i], angle=90)
            augmented_images.append(rotated)
            augmented_labels.append(labels[i])
        
        return augmented_images, augmented_labels
    
    def create_batches(self, images, labels, batch_size=32):
        batches = []
        
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i+batch_size]
            batch_labels = labels[i:i+batch_size]
            
            if len(batch_images) > 0:  # Handle empty batches
                batch_tensor = torch.stack(batch_images)
                label_tensor = torch.tensor(batch_labels, dtype=torch.long)
                batches.append((batch_tensor, label_tensor))
        
        return batches
    
    def compute_statistics(self, images):
        if len(images) == 0:
            return {}
            
        all_images = torch.stack(images)
        
        return {
            'overall_mean': torch.mean(all_images).item(),
            'overall_std': torch.std(all_images).item(),
            'min_value': torch.min(all_images).item(),
            'max_value': torch.max(all_images).item(),
            'channel_means': torch.mean(all_images, dim=[0, 2, 3]),
            'channel_stds': torch.std(all_images, dim=[0, 2, 3])
        }
    
    def process_dataset(self, batch_size=32):
        print("Loading data...")
        num_images = self.load_data()
        
        if num_images == 0:
            return [], {}
        
        print(f"Processing {num_images} images...")
        
        all_batches = []
        
        # Streaming statistics accumulators: each image is loaded from disk
        # exactly once, and no copy of the whole dataset is kept in memory
        mean_t = torch.tensor(self.mean).view(-1, 1, 1)
        std_t = torch.tensor(self.std).view(-1, 1, 1)
        pixels_per_channel = 0
        channel_sum = None
        channel_sq_sum = None
        min_value, max_value = float('inf'), float('-inf')
        
        for i in range(0, num_images, batch_size):
            end_idx = min(i + batch_size, num_images)
            batch_images = []
            batch_labels = [int(l) for l in self.labels[i:end_idx]]
            
            for j in range(i, end_idx):
                # Load and preprocess ONCE, without normalization
                img = self.preprocess_image(self.image_paths[j], normalize=False)
                
                # Update running statistics from the unnormalized tensor
                if channel_sum is None:
                    channel_sum = torch.zeros(img.shape[0])
                    channel_sq_sum = torch.zeros(img.shape[0])
                channel_sum += img.sum(dim=[1, 2])
                channel_sq_sum += (img ** 2).sum(dim=[1, 2])
                pixels_per_channel += img.shape[1] * img.shape[2]
                min_value = min(min_value, img.min().item())
                max_value = max(max_value, img.max().item())
                
                # Normalize the already-loaded tensor for the training batch
                # (identical to transforms.Normalize: per-channel (x - mean) / std)
                batch_images.append((img - mean_t) / std_t)
            
            # Augment batch
            aug_images, aug_labels = self.augment_data(batch_images, batch_labels)
            
            # Create batch tensors
            batch_tensor = torch.stack(aug_images)
            label_tensor = torch.tensor(aug_labels, dtype=torch.long)
            all_batches.append((batch_tensor, label_tensor))
        
        # Assemble statistics from the streaming accumulators
        # (population variance via E[x^2] - E[x]^2; clamp guards tiny negatives
        # from floating-point rounding)
        print("Computing statistics...")
        channel_means = channel_sum / pixels_per_channel
        channel_vars = channel_sq_sum / pixels_per_channel - channel_means ** 2
        total_pixels = pixels_per_channel * channel_sum.shape[0]
        overall_mean = channel_sum.sum() / total_pixels
        overall_var = channel_sq_sum.sum() / total_pixels - overall_mean ** 2
        stats = {
            'overall_mean': overall_mean.item(),
            'overall_std': torch.sqrt(torch.clamp(overall_var, min=0.0)).item(),
            'min_value': min_value,
            'max_value': max_value,
            'channel_means': channel_means,
            'channel_stds': torch.sqrt(torch.clamp(channel_vars, min=0.0)),
        }
        
        return all_batches, stats
```

### Part B: Code Enhancements

**Enhancement 1: Error Handling and Validation**

```python
import os

def preprocess_image(self, image_path, normalize=True):
    try:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        image = Image.open(image_path)
        
        # Validate image
        if image.mode not in ['RGB', 'L']:
            image = image.convert('RGB')
        
        # Check image size
        if image.size[0] < 32 or image.size[1] < 32:
            print(f"Warning: Small image {image_path}: {image.size}")
        
        transform_list = [
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor()
        ]
        
        if normalize:
            transform_list.append(
                transforms.Normalize(mean=self.mean, std=self.std)
            )
        
        transform = transforms.Compose(transform_list)
        processed = transform(image)
        
        # Validate output tensor
        if processed.shape[0] not in [1, 3]:  # Grayscale or RGB
            raise ValueError(f"Unexpected number of channels: {processed.shape[0]}")
            
        return processed
        
    except Exception as e:
        print(f"Error processing {image_path}: {str(e)}")
        # Return a default black image
        return torch.zeros(3, self.image_size, self.image_size)
```

*Benefits*:
- **Data Preprocessing (2.2)**: Robust handling of corrupted or missing data
- **Probability (2.6)**: Graceful degradation under uncertainty
- **Documentation (2.7)**: Clear error messages for debugging

**Enhancement 2: Memory-Efficient Data Loading**

```python
class MemoryEfficientDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, labels, processor):
        self.image_paths = image_paths
        self.labels = labels
        self.processor = processor
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = self.processor.preprocess_image(self.image_paths[idx])
        label = self.labels[idx]
        return image, label

# Use with DataLoader
def create_dataloader(self, batch_size=32, num_workers=4):
    dataset = MemoryEfficientDataset(self.image_paths, self.labels, self)
    dataloader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True  # Faster GPU transfer
    )
    return dataloader
```

*Benefits*:
- **Data Manipulation (2.1)**: Efficient memory usage with lazy loading
- **Linear Algebra (2.3)**: Better batching for matrix operations
- **Automatic Differentiation (2.5)**: Integrates with PyTorch training loops

**Enhancement 3: Configurable Augmentation Pipeline**

```python
def create_augmentation_pipeline(self, augmentation_config):
    """Create flexible augmentation pipeline based on config"""
    augmentations = []
    
    if augmentation_config.get('horizontal_flip', False):
        augmentations.append(
            transforms.RandomHorizontalFlip(p=augmentation_config.get('flip_prob', 0.5))
        )
    
    if augmentation_config.get('rotation', False):
        angle = augmentation_config.get('rotation_angle', 10)
        augmentations.append(
            transforms.RandomRotation(degrees=angle)
        )
    
    if augmentation_config.get('color_jitter', False):
        augmentations.append(
            transforms.ColorJitter(
                brightness=0.1, 
                contrast=0.1, 
                saturation=0.1, 
                hue=0.1
            )
        )
    
    return transforms.Compose(augmentations)

# Usage
config = {
    'horizontal_flip': True,
    'flip_prob': 0.5,
    'rotation': True,
    'rotation_angle': 15,
    'color_jitter': True
}

self.augmentation_pipeline = self.create_augmentation_pipeline(config)
```

*Benefits*:
- **Data Preprocessing (2.2)**: Flexible data augmentation strategies
- **Probability (2.6)**: Controlled randomness in augmentation
- **Documentation (2.7)**: Clear configuration and extensibility

## Learning Connections
This coding question integrates:
- **Data Manipulation (2.1)**: Tensor operations, memory management
- **Data Preprocessing (2.2)**: Image processing, data quality
- **Linear Algebra (2.3)**: Batch tensor operations, shape consistency
- **Probability (2.6)**: Handling uncertainty and errors
- **Documentation (2.7)**: Code organization and error handling

## Professional Skills Tested
- **Debugging**: Systematic error identification
- **Code Review**: Understanding common mistakes
- **Optimization**: Memory and computational efficiency
- **Best Practices**: Error handling and maintainable code
- **Framework Integration**: Working with PyTorch ecosystem

*Course: Introduction to Deep Learning*  
*Chapter: 2. Preliminaries - Practical Implementation*
