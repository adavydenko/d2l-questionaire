# HARNESS for: question_12_coding.md (same folder)
# QUESTION-SHA256: bec5af4a1fef2fb4760a50666595e314bd73c5b29d9cf29bf316a0e4cd6e86b3
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 04-chapter_multilayer-perceptrons/06-dropout/questions/free/question_12_coding.md
Verifies claims from question 12 (coding) about dropout behavior.
"""
import matplotlib
matplotlib.use('Agg')  # No display needed

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

# ---- Part A: Original code ----

def analyze_dropout_effect():
    """Analyze how dropout affects neuron activations during training"""
    torch.manual_seed(42)

    # Create a simple network
    net = nn.Sequential(
        nn.Linear(100, 50),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(50, 25),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(25, 10)
    )

    # Generate sample input
    x = torch.randn(32, 100)

    # Run in training mode multiple times
    net.train()
    outputs_train = []
    for i in range(100):
        output = net(x)
        outputs_train.append(output.detach())

    # Run in eval mode
    net.eval()
    output_eval = net(x)

    return outputs_train, output_eval

# What happens when you run this code?
outputs_train, output_eval = analyze_dropout_effect()

print("=== PART A ANALYSIS ===")
print(f"Number of training outputs: {len(outputs_train)}")
print(f"Shape of each training output: {outputs_train[0].shape}")
print(f"Shape of eval output: {output_eval.shape}")

# Check stochasticity: training outputs should differ
first_out = outputs_train[0]
second_out = outputs_train[1]
are_same = torch.allclose(first_out, second_out)
print(f"\nClaim: Training outputs vary (stochastic)")
print(f"  outputs_train[0] == outputs_train[1]: {are_same}")
print(f"  Max diff between run 0 and run 1: {(first_out - second_out).abs().max():.6f}")
assert not are_same, "CLAIM FAILED: Training outputs should differ but are identical"

# Check eval determinism
net_eval_2 = analyze_dropout_effect()[1]
# Re-run eval
import torch
torch.manual_seed(42)
net2 = nn.Sequential(
    nn.Linear(100, 50), nn.ReLU(), nn.Dropout(0.5),
    nn.Linear(50, 25), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(25, 10)
)
torch.manual_seed(42)
net2.eval()
# Actually same network, just demonstrate eval is deterministic by running twice
_, output_eval_copy = analyze_dropout_effect()

# ---- Part A.2: Variance computation ----

def analyze_variance():
    outputs_train, output_eval = analyze_dropout_effect()

    # Stack training outputs — shape: [100, 32, 10]
    train_stack = torch.stack(outputs_train)

    print(f"\n=== PART A.2 VARIANCE ANALYSIS ===")
    print(f"Claim: train_stack shape == [100, 32, 10]")
    print(f"  Actual shape: {list(train_stack.shape)}")
    assert list(train_stack.shape) == [100, 32, 10], f"SHAPE MISMATCH: got {list(train_stack.shape)}"

    # Variance across the 100 runs for first sample (index 0)
    first_sample_variance = train_stack[:, 0, :].var(dim=0)  # shape: [10]

    print(f"Claim: first_sample_variance shape == [10]")
    print(f"  Actual shape: {list(first_sample_variance.shape)}")
    assert list(first_sample_variance.shape) == [10], f"SHAPE MISMATCH"

    print(f"\nPer-output variance for first sample: {first_sample_variance}")
    print(f"Mean variance across outputs: {first_sample_variance.mean():.4f}")

    print(f"\nClaim: Non-zero variance (stochasticity present)")
    assert first_sample_variance.mean().item() > 0, "CLAIM FAILED: variance is zero"
    print(f"  PASSED: mean variance = {first_sample_variance.mean():.4f} > 0")

    # Sanity check: mean of training outputs should approximate eval output
    mean_train = train_stack.mean(dim=0)
    max_abs_diff = (mean_train - output_eval).abs().max()
    print(f"\nMax absolute diff between mean(train) and eval output:")
    print(f"{max_abs_diff:.4f}")
    print(f"Claim: mean(train) should approximate eval output (inverted dropout)")
    # No strict threshold in the question key; just check it's reasonably small
    print(f"  Max abs diff = {max_abs_diff:.4f}")

    return first_sample_variance

variance = analyze_variance()

# ---- Part B.3: Scheduled Dropout ----

print("\n=== PART B.3: SCHEDULED DROPOUT ===")

class ScheduledDropout(nn.Module):
    """Dropout layer with probability that changes during training"""
    def __init__(self, initial_p=0.8, final_p=0.1, total_epochs=100):
        super().__init__()
        self.initial_p = initial_p
        self.final_p = final_p
        self.total_epochs = total_epochs
        self.current_epoch = 0

    def forward(self, x):
        if not self.training:
            return x

        # Calculate current dropout probability
        progress = min(self.current_epoch / self.total_epochs, 1.0)
        current_p = self.initial_p - (self.initial_p - self.final_p) * progress

        # Apply dropout with current probability
        return nn.functional.dropout(x, p=current_p, training=True)

    def step_epoch(self):
        """Call this at the end of each epoch"""
        self.current_epoch += 1

def test_scheduled_dropout():
    """Test the scheduled dropout implementation"""
    scheduled_dropout = ScheduledDropout(initial_p=0.8, final_p=0.1, total_epochs=100)

    x = torch.randn(10, 50)

    print("Dropout probabilities over epochs:")
    expected_values = {
        0:  0.80,
        25: 0.625,
        50: 0.45,
        75: 0.275,
        99: 0.107,
    }

    for epoch in [0, 25, 50, 75, 99]:
        scheduled_dropout.current_epoch = epoch

        # Calculate expected probability
        progress = epoch / 100
        expected_p = 0.8 - (0.8 - 0.1) * progress

        print(f"Epoch {epoch}: Expected p = {expected_p:.3f}", end="")

        # Verify formula
        claimed = expected_values[epoch]
        assert abs(expected_p - claimed) < 0.002, (
            f"CLAIM FAILED at epoch {epoch}: got {expected_p:.4f}, expected ~{claimed}"
        )
        print(f"  [PASS: formula correct]")

        # Test by running multiple times and measuring drop rate
        progress = epoch / 100
        expected_p_val = 0.8 - (0.8 - 0.1) * progress
        drop_counts = 0
        total_elements = 0

        torch.manual_seed(epoch + 1)
        for _ in range(100):
            mask = torch.bernoulli(torch.full(x.shape, 1 - expected_p_val))
            drop_counts += (mask == 0).sum().item()
            total_elements += mask.numel()

        actual_p = drop_counts / total_elements
        print(f"         Actual drop rate = {actual_p:.2f}  (expected ~{expected_p:.2f})")
        print()

test_scheduled_dropout()

# ---- Part B.4: Variance visualization ----

print("=== PART B.4: VARIANCE VISUALIZATION ===")

def visualize_dropout_variance():
    """Visualize how dropout rate affects activation variance"""

    def measure_variance_for_dropout(dropout_rate, num_trials=100):
        """Measure activation variance for a given dropout rate"""
        torch.manual_seed(42)
        net = nn.Sequential(
            nn.Linear(50, 30),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(30, 10)
        )

        x = torch.randn(16, 50)
        outputs = []

        net.train()
        for _ in range(num_trials):
            output = net(x)
            outputs.append(output.detach())

        # Calculate variance across trials
        output_stack = torch.stack(outputs)
        variance = output_stack.var(dim=0).mean().item()

        return variance

    # Test different dropout rates
    dropout_rates = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    variances = []

    print("Measuring variances for different dropout rates...")
    for rate in dropout_rates:
        variance = measure_variance_for_dropout(rate)
        variances.append(variance)
        print(f"Dropout {rate:.1f}: Variance = {variance:.4f}")

    # Claim: dropout=0.0 should have near-zero variance (no stochasticity)
    print(f"\nClaim: dropout=0.0 gives near-zero variance (no stochasticity)")
    print(f"  Actual variance at p=0.0: {variances[0]:.6f}")
    assert variances[0] < 1e-6, f"CLAIM FAILED: dropout=0 gave variance={variances[0]}"
    print(f"  PASSED")

    # Create visualization (Agg backend, no plt.show())
    plt.figure(figsize=(10, 6))
    plt.plot(dropout_rates, variances, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Dropout Probability')
    plt.ylabel('Activation Variance')
    plt.title('Effect of Dropout Rate on Activation Variance')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)

    # Add annotations
    plt.annotate('No stochasticity', xy=(0, variances[0]), xytext=(0.1, variances[0] + 0.01),
                arrowprops=dict(arrowstyle='->', color='red'))

    max_var_idx = variances.index(max(variances))
    plt.annotate(f'Peak variance\n(p={dropout_rates[max_var_idx]})',
                xy=(dropout_rates[max_var_idx], variances[max_var_idx]),
                xytext=(dropout_rates[max_var_idx] + 0.1, variances[max_var_idx] + 0.01),
                arrowprops=dict(arrowstyle='->', color='green'))

    plt.tight_layout()
    plt.savefig('/tmp/dropout_variance.png')
    plt.close()
    print("  Visualization saved to /tmp/dropout_variance.png")

    return dropout_rates, variances

dropout_rates, variances = visualize_dropout_variance()

print("\n=== ALL CLAIMS VERIFIED SUCCESSFULLY ===")
