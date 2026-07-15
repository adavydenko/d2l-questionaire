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

Answer each sub-task in 3–6 sentences (or equivalent pseudocode). Focus on PyTorch parameter-access mechanics covered in this chapter; you do not need to implement a full training loop or plotting code.

1. **Feature importance (input layer):** Write a single expression using `self.model.feature_embedding.weight.data` to produce a 1-D tensor of length 50 where entry *i* measures how strongly input feature *i* influences the embedding. State which reduction (e.g., mean absolute value across `dim=0`) you use and why. (Do not use external libraries such as SHAP.)

2. **Tracking parameter changes:** Describe, in pseudocode or prose, how you would use `model.named_parameters()` to record the Frobenius norm of each parameter tensor after every training epoch, so that you can later detect unusually large or small norm changes. Name the PyTorch attribute you read and how you store the snapshots.

3. **Extracting intermediate representations:** Write the three-line PyTorch snippet that registers a `register_forward_hook` on `self.model.hidden_1` to capture that layer's output activations for a single forward pass, then removes the hook. Assume the hook stores its result in a pre-defined `activations` dict keyed by layer name.

4. **Regulatory summary:** Given the results from tasks 1–3, list the two most concrete pieces of evidence (one from task 1, one from task 2) you would include in a one-page regulatory report to show that the model's decisions are traceable to specific input features and that training was stable.

---

## **Solution:**

### Task 1 — Feature importance

```python
# feature_embedding.weight.data has shape [128, 50]: rows = output neurons, cols = input features.
# Mean absolute value across dim=0 averages each input feature's contribution over all 128 output neurons.
importance = torch.mean(torch.abs(model.feature_embedding.weight.data), dim=0)  # shape [50]
```

We reduce across `dim=0` (the output dimension) because each input feature connects to every embedding neuron; the mean absolute weight summarises the average magnitude of that connection across the entire embedding space. (The L2 column norm, `weight.data.norm(dim=0)`, is an equally valid proxy and would also receive full credit.)

### Task 2 — Tracking parameter norms

```python
epoch_norms = {}                              # keyed by epoch number
for name, param in model.named_parameters():
    epoch_norms[name] = param.data.norm().item()   # Frobenius norm via .norm()
history.append(epoch_norms)                  # append after each epoch
```

We read `param.data` (the raw tensor, no gradient tracking) and call `.norm()` which computes the Frobenius norm. Appending the dict to a `history` list lets us compare consecutive epochs to flag sudden norm jumps or collapses.

### Task 3 — Forward hook on `hidden_1`

```python
activations = {}
hook = model.hidden_1.register_forward_hook(
    lambda module, inp, out: activations.update({'hidden_1': out.detach()})
)
_ = model(sample_input)   # single forward pass
hook.remove()
```

### Task 4 — Regulatory evidence

1. **From task 1:** A ranked table of the top-10 input features by mean absolute weight, showing their importance scores — this directly links model decisions to named input features.
2. **From task 2:** A per-epoch plot (or table) of the Frobenius norm of `feature_embedding.weight` and `risk_classifier.weight` across all training epochs, demonstrating that norms changed monotonically and did not spike, which is evidence of stable, well-behaved training.

---

## **Related Concepts:**
- Model interpretability in finance
- Regulatory compliance for ML models
- Feature importance analysis  
- Training monitoring and diagnostics