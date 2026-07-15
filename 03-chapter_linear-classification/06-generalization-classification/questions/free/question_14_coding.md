# Question 14: Deep Learning Generalization Coding

**Type:** Coding Exercise with Analysis  
**Difficulty:** Medium-Hard  
**Learning Objective:** Explore the generalization puzzle in deep learning through experimentation  
**Estimated Time:** 50 minutes

**Scope note:** Advanced implementation question that requires familiarity with PyTorch CNN design, data loading, and full training loops — material that goes beyond what is covered in this chapter alone. Intended as a bonus/project task rather than a timed exam item. In an exam setting, a high-quality written description of each function's design and the expected experimental outcome is an acceptable substitute for working code.

## Question
Implement an experiment to demonstrate the generalization puzzle mentioned in the chapter: that deep networks can memorize random labels but still generalize well on real data.

Write PyTorch code that:
1. Creates a simple CNN for CIFAR-10 classification
2. Trains the model on both real labels and completely random labels
3. Compares training and test performance in both cases
4. Analyzes what this tells us about VC dimension and classical theory

Complete the following code template:

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt

def create_model():
    """Create a simple CNN model."""
    # TODO: Implement a basic CNN
    pass

def train_model(model, train_loader, test_loader, epochs=10):
    """Train model and return training/test accuracies."""
    # TODO: Implement training loop
    pass

def create_random_labels(dataset):
    """Create completely random labels for the dataset."""
    # TODO: Implement random label generation
    pass

# Main experiment
if __name__ == "__main__":
    # Load CIFAR-10
    # TODO: Implement data loading
    
    # Experiment 1: Real labels
    print("Training with real labels...")
    # TODO: Train with real labels
    
    # Experiment 2: Random labels  
    print("Training with random labels...")
    # TODO: Train with random labels
    
    # Analysis
    # TODO: Compare results and discuss implications
```

## Correct Answer

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import copy

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

def create_model():
    """Create a simple CNN model."""
    class SimpleCNN(nn.Module):
        def __init__(self, num_classes=10):
            super(SimpleCNN, self).__init__()
            self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
            self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            self.fc1 = nn.Linear(64 * 8 * 8, 128)
            self.fc2 = nn.Linear(128, num_classes)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(0.5)
            
        def forward(self, x):
            x = self.pool(self.relu(self.conv1(x)))
            x = self.pool(self.relu(self.conv2(x)))
            x = x.view(-1, 64 * 8 * 8)
            x = self.relu(self.fc1(x))
            x = self.dropout(x)
            x = self.fc2(x)
            return x
    
    return SimpleCNN()

def train_model(model, train_loader, test_loader, epochs=10, device='cpu'):
    """Train model and return training/test accuracies."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    train_accuracies = []
    test_accuracies = []
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            pred = output.argmax(dim=1, keepdim=True)
            train_correct += pred.eq(target.view_as(pred)).sum().item()
            train_total += target.size(0)
        
        train_acc = 100. * train_correct / train_total
        
        # Testing
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1, keepdim=True)
                test_correct += pred.eq(target.view_as(pred)).sum().item()
                test_total += target.size(0)
        
        test_acc = 100. * test_correct / test_total
        
        train_accuracies.append(train_acc)
        test_accuracies.append(test_acc)
        
        if epoch % 2 == 0:
            print(f'Epoch {epoch}: Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%')
    
    return train_accuracies, test_accuracies

def create_random_labels(dataset):
    """Create completely random labels for the dataset."""
    # Create a copy of the dataset
    random_dataset = copy.deepcopy(dataset)
    
    # Generate random labels
    num_samples = len(dataset)
    random_labels = np.random.randint(0, 10, num_samples)
    
    # Replace the targets
    for i in range(num_samples):
        random_dataset.targets[i] = random_labels[i]
    
    return random_dataset

def plot_results(real_train, real_test, random_train, random_test):
    """Plot training curves for comparison."""
    epochs = range(len(real_train))
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, real_train, 'b-', label='Training (Real Labels)', linewidth=2)
    plt.plot(epochs, real_test, 'b--', label='Test (Real Labels)', linewidth=2)
    plt.plot(epochs, random_train, 'r-', label='Training (Random Labels)', linewidth=2)
    plt.plot(epochs, random_test, 'r--', label='Test (Random Labels)', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training vs Test Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, np.array(real_train) - np.array(real_test), 'b-', 
             label='Generalization Gap (Real)', linewidth=2)
    plt.plot(epochs, np.array(random_train) - np.array(random_test), 'r-', 
             label='Generalization Gap (Random)', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Training - Test Accuracy (%)')
    plt.title('Generalization Gap')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('generalization_experiment.png', dpi=300, bbox_inches='tight')
    plt.show()

# Main experiment
if __name__ == "__main__":
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load CIFAR-10 (smaller subset for demonstration)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Use smaller dataset for faster training
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                                download=True, transform=transform)
    test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                               download=True, transform=transform)
    
    # Use subset for demonstration (first 5000 training samples)
    train_indices = list(range(5000))
    train_subset = torch.utils.data.Subset(train_dataset, train_indices)
    
    # Create data loaders
    train_loader_real = torch.utils.data.DataLoader(train_subset, batch_size=128, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Experiment 1: Real labels
    print("\n=== Experiment 1: Training with REAL labels ===")
    model_real = create_model()
    real_train_acc, real_test_acc = train_model(model_real, train_loader_real, test_loader, 
                                               epochs=10, device=device)
    
    # Create random labels dataset
    random_dataset = create_random_labels(train_subset.dataset)
    random_subset = torch.utils.data.Subset(random_dataset, train_indices)
    train_loader_random = torch.utils.data.DataLoader(random_subset, batch_size=128, shuffle=True)
    
    # Experiment 2: Random labels
    print("\n=== Experiment 2: Training with RANDOM labels ===")
    model_random = create_model()
    random_train_acc, random_test_acc = train_model(model_random, train_loader_random, test_loader,
                                                   epochs=10, device=device)
    
    # Results Summary
    print("\n=== RESULTS SUMMARY ===")
    print(f"Real Labels - Final Train Acc: {real_train_acc[-1]:.2f}%, Final Test Acc: {real_test_acc[-1]:.2f}%")
    print(f"Random Labels - Final Train Acc: {random_train_acc[-1]:.2f}%, Final Test Acc: {random_test_acc[-1]:.2f}%")
    print(f"Real Labels - Generalization Gap: {real_train_acc[-1] - real_test_acc[-1]:.2f}%")
    print(f"Random Labels - Generalization Gap: {random_train_acc[-1] - random_test_acc[-1]:.2f}%")
    
    # Plot results
    plot_results(real_train_acc, real_test_acc, random_train_acc, random_test_acc)
    
    # Analysis
    print("\n=== ANALYSIS: Implications for Statistical Learning Theory ===")
    print("\n1. MEMORIZATION CAPABILITY:")
    print(f"   - The model achieved {random_train_acc[-1]:.1f}% accuracy on random labels")
    print("   - This demonstrates the model can memorize arbitrary labelings")
    print("   - According to VC theory, this suggests very high or infinite VC dimension")
    
    print("\n2. GENERALIZATION PARADOX:")
    print(f"   - Despite memorization capability, real labels generalize well ({real_test_acc[-1]:.1f}% test accuracy)")
    print(f"   - Random labels show no generalization ({random_test_acc[-1]:.1f}% test accuracy)")
    print("   - Same model architecture, same capacity, different behavior!")
    
    print("\n3. CLASSICAL THEORY LIMITATIONS:")
    print("   - VC dimension predicts poor generalization for high-capacity models")
    print("   - Reality: generalization depends on DATA STRUCTURE, not just model capacity")
    print("   - SGD optimization has implicit regularization effects not captured by VC theory")
    
    print("\n4. PRACTICAL IMPLICATIONS:")
    print("   - Model capacity alone doesn't determine generalization")
    print("   - Data quality and structure are crucial")
    print("   - Need new theoretical frameworks beyond classical statistical learning theory")
    print("   - Optimization algorithm matters (SGD vs. memorization)")
    
    print("\nThis experiment illustrates why classical VC theory is insufficient for")
    print("understanding modern deep learning generalization!")
```

## Expected Output Pattern
```
Using device: cpu

=== Experiment 1: Training with REAL labels ===
Epoch 0: Train Acc: 23.45%, Test Acc: 24.12%
Epoch 2: Train Acc: 45.67%, Test Acc: 43.21%
...
Epoch 8: Train Acc: 78.34%, Test Acc: 65.43%

=== Experiment 2: Training with RANDOM labels ===
Epoch 0: Train Acc: 12.34%, Test Acc: 10.45%
Epoch 2: Train Acc: 35.67%, Test Acc: 9.87%
...
Epoch 8: Train Acc: 85.23%, Test Acc: 10.12%

=== RESULTS SUMMARY ===
Real Labels - Final Train Acc: 78.34%, Final Test Acc: 65.43%
Random Labels - Final Train Acc: 85.23%, Final Test Acc: 10.12%
Real Labels - Generalization Gap: 12.91%
Random Labels - Generalization Gap: 75.11%
```

## Key Learning Points
- Models can memorize random data (high VC dimension) but still generalize on real data
- Generalization depends on data structure, not just model capacity
- Classical VC theory cannot explain deep learning's success
- Optimization algorithms have implicit regularization effects

## Related Concepts
- Implicit regularization
- Double descent phenomenon
- Lottery ticket hypothesis
- Modern generalization theory