"""
Harness for: 05 - calculus / free / question_12_coding.md
Verifies: custom PolynomialLayer, training loop, gradient analysis.
"""
import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

# ── Part A: PolynomialLayer ────────────────────────────────────────────────────
class PolynomialLayer(nn.Module):
    def __init__(self, input_size):
        super(PolynomialLayer, self).__init__()
        self.a = nn.Parameter(torch.randn(input_size) * 0.1)
        self.b = nn.Parameter(torch.randn(input_size) * 0.1)
        self.c = nn.Parameter(torch.randn(input_size) * 0.1)
        self.d = nn.Parameter(torch.randn(input_size) * 0.1)

    def forward(self, x):
        return self.a * x**3 + self.b * x**2 + self.c * x + self.d

    def analytical_gradient(self, x):
        with torch.no_grad():
            return 3 * self.a * x**2 + 2 * self.b * x + self.c


# ── Part B: data & model helpers ──────────────────────────────────────────────
def create_synthetic_data(n_samples=1000):
    torch.manual_seed(42)
    x = torch.linspace(0, 1, n_samples).unsqueeze(1)
    y = torch.sin(2 * np.pi * x) + 0.1 * torch.randn_like(x)
    return x, y

def create_model():
    torch.manual_seed(42)
    return nn.Sequential(
        nn.Linear(1, 10),
        PolynomialLayer(10),
        nn.Linear(10, 1)
    )

def train_model(model, x_train, y_train, epochs=1000):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    loss_history = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        y_pred = model(x_train)
        loss = criterion(y_pred, y_train)
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())
        if (epoch + 1) % 100 == 0:
            total_norm = 0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** (1. / 2)
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}, '
                  f'Gradient norm: {total_norm:.6f}')
    return loss_history


# ── Part C: gradient analysis ─────────────────────────────────────────────────
def analyze_gradients(model, x_sample, y_sample):
    poly_layer = model[1]
    x_sample = x_sample.detach().requires_grad_(True)

    criterion = nn.MSELoss()
    y_pred = model(x_sample)
    loss = criterion(y_pred, y_sample)
    loss.backward()
    pytorch_grad = x_sample.grad.clone()

    with torch.no_grad():
        hidden = model[0](x_sample)
        poly_out = poly_layer(hidden)
        out = model[2](poly_out)
        N = x_sample.shape[0]

        dl_dout = 2.0 / N * (out - y_sample)
        W2 = model[2].weight            # [1, 10]
        dl_dpoly = dl_dout * W2         # [N, 10]
        fprime = poly_layer.analytical_gradient(hidden)   # [N, 10]
        dl_dhidden = dl_dpoly * fprime  # [N, 10]
        W1 = model[0].weight            # [10, 1]
        analytical_total = dl_dhidden @ W1   # [N, 1]

    print(f"\n--- Gradient Analysis ---")
    print(f"PyTorch gradient shape: {pytorch_grad.shape}")
    print(f"PyTorch gradient (first 5): {pytorch_grad[:5].flatten()}")
    print(f"Analytical gradient shape: {analytical_total.shape}")
    print(f"Analytical gradient (first 5): {analytical_total[:5].flatten()}")

    rel_error = torch.abs(pytorch_grad - analytical_total) / (torch.abs(analytical_total) + 1e-8)
    max_rel = rel_error.max().item()
    mean_rel = rel_error.mean().item()
    print(f"Max relative error: {max_rel:.2e}")
    print(f"Mean relative error: {mean_rel:.2e}")

    # CLAIM: gradients should match very closely (machine-precision level)
    print(f"\nCLAIM CHECK: max relative error < 1e-4: {max_rel < 1e-4}")
    print(f"CLAIM CHECK: mean relative error < 1e-4: {mean_rel < 1e-4}")
    return pytorch_grad, analytical_total, max_rel, mean_rel


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    # Generate data
    x_train, y_train = create_synthetic_data(1000)
    x_test, y_test = create_synthetic_data(200)

    # Create model
    model = create_model()
    print("CLAIM CHECK: Model architecture:")
    print(model)
    assert isinstance(model[0], nn.Linear), "Layer 0 should be nn.Linear"
    assert isinstance(model[1], PolynomialLayer), "Layer 1 should be PolynomialLayer"
    assert isinstance(model[2], nn.Linear), "Layer 2 should be nn.Linear"
    assert model[0].in_features == 1 and model[0].out_features == 10
    assert model[2].in_features == 10 and model[2].out_features == 1
    print("CLAIM CHECK: Architecture assertions passed.")

    # Train (1000 epochs — quick enough on CPU for a small network)
    print("\nTraining model (1000 epochs)...")
    loss_history = train_model(model, x_train, y_train, epochs=1000)

    # Check loss decreases
    first_loss = loss_history[0]
    last_loss = loss_history[-1]
    print(f"\nFirst loss: {first_loss:.6f}")
    print(f"Last loss:  {last_loss:.6f}")
    print(f"CLAIM CHECK: Training loss decreases: {last_loss < first_loss}")

    # Gradient analysis
    print("\nAnalyzing gradients on 10 test samples...")
    pytorch_grad, analytical_grad, max_rel, mean_rel = analyze_gradients(
        model, x_test[:10], y_test[:10]
    )

    # Visualize (save to /tmp to avoid cwd clutter)
    model.eval()
    with torch.no_grad():
        y_pred_train = model(x_train)
        y_pred_test = model(x_test)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0,0].scatter(x_train.numpy(), y_train.numpy(), alpha=0.3, label='Training data')
    axes[0,0].plot(x_test.numpy(), y_pred_test.numpy(), 'r-', label='Learned function')
    axes[0,0].plot(x_test.numpy(), y_test.numpy(), 'g--', label='True function')
    axes[0,0].set_title('Model Fit'); axes[0,0].legend()

    axes[0,1].plot(loss_history)
    axes[0,1].set_title('Training Loss')
    axes[0,1].set_xlabel('Epoch'); axes[0,1].set_ylabel('MSE Loss')
    axes[0,1].set_yscale('log')

    poly_layer = model[1]
    for param_name, values in [('a', poly_layer.a.detach().numpy()),
                                ('b', poly_layer.b.detach().numpy()),
                                ('c', poly_layer.c.detach().numpy()),
                                ('d', poly_layer.d.detach().numpy())]:
        axes[1,0].hist(values, alpha=0.7, label=f'Parameter {param_name}')
    axes[1,0].set_title('Parameter Distributions'); axes[1,0].legend()

    x_range = torch.linspace(-2, 2, 100)
    with torch.no_grad():
        for i in [0, 1, 2]:
            y_poly = (poly_layer.a[i] * x_range**3 +
                      poly_layer.b[i] * x_range**2 +
                      poly_layer.c[i] * x_range +
                      poly_layer.d[i])
            axes[1,1].plot(x_range.numpy(), y_poly.numpy(), label=f'Neuron {i}')
    axes[1,1].set_title('Learned Polynomial Activations')
    axes[1,1].legend(); axes[1,1].grid(True)

    plt.tight_layout()
    plt.savefig('/tmp/polynomial_layer_analysis.png', dpi=100, bbox_inches='tight')
    print("\nVisualization saved to /tmp/polynomial_layer_analysis.png")

    # Final test loss
    with torch.no_grad():
        test_loss = nn.MSELoss()(model(x_test), y_test)
        print(f"\nFinal test loss: {test_loss.item():.6f}")

    print("\n=== SUMMARY ===")
    print(f"Architecture: correct (Linear(1->10) -> PolynomialLayer(10) -> Linear(10->1))")
    print(f"Training converges: {last_loss < first_loss}")
    print(f"Max relative gradient error: {max_rel:.2e} (expected ~machine precision)")
    print(f"Mean relative gradient error: {mean_rel:.2e} (expected ~machine precision)")
    print(f"Gradient claim (errors < 1e-4): {max_rel < 1e-4 and mean_rel < 1e-4}")

if __name__ == "__main__":
    main()
