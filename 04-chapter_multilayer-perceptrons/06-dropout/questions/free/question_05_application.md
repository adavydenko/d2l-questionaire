# Question 5 - Application

## Question Details
- **Question Number:** 5
- **Question Type:** Problem Solving
- **Difficulty Level:** Medium
- **Learning Objective:** Students can analyze and troubleshoot dropout-related training issues
- **Estimated Time:** 5 minutes
- **Related Topics:** Training Dynamics, Debugging, Performance Analysis

## Question Text
A student implements dropout in their neural network using a custom forward pass and observes the following behavior:
- Training accuracy steadily increases to 95%
- Validation accuracy plateaus around 60% and fluctuates noticeably from epoch to epoch, even late in training
- Inspecting the code, validation predictions are produced with the same forward pass used for training — the model is never switched to evaluation mode
- When they temporarily disable dropout everywhere, validation accuracy jumps to about 85% and the epoch-to-epoch fluctuation disappears

What is the most likely issue and how should they fix it?

A) Dropout probability is too low; increase it to 0.5-0.7 range
B) Dropout probability is too high; reduce it to 0.1-0.3 range
C) Dropout is incorrectly applied during validation; ensure it's only used during training
D) The learning rate is too high; reduce it when using dropout

## Answer
**Correct Answer:** C) Dropout is incorrectly applied during validation; ensure it's only used during training

## Detailed Explanation

**Analysis of symptoms:**
1. **Never switching to evaluation mode:** Using the training forward pass for validation means dropout keeps randomly zeroing activations at prediction time
2. **Low AND noisy validation accuracy:** Each validation prediction runs through a different randomly thinned subnetwork, so accuracy is both systematically degraded (60%) and unstable across epochs
3. **Large jump when dropout is disabled (60% → 85%):** Removing dropout removes the corruption at prediction time, revealing the model's true generalisation level — this is far too large an effect to come from a regularisation strength problem
4. **Fluctuation disappears without dropout:** Deterministic predictions confirm the noise came from stochastic dropout masks at evaluation time

**Why C is correct:**
Dropout is a training-time regulariser. At evaluation the full network must be used (with activations already scaled appropriately — inverted dropout handles this during training). In PyTorch this is exactly what `model.eval()` does: it puts `nn.Dropout` layers into identity mode. The student's custom forward pass skips this step, so validation metrics are computed on randomly damaged networks. The fix: call `model.eval()` (and `torch.no_grad()`) for validation, and `model.train()` when resuming training.

**Why other options are incorrect:**
- **A) Incorrect:** If dropout were merely too weak, validation accuracy would be stable, and disabling dropout would typically *widen* the train-validation gap, not raise validation accuracy by 25 points
- **B) Incorrect:** Dropout that is too high mainly suppresses training accuracy (not observed — training reaches 95%) and cannot explain the epoch-to-epoch noise in validation accuracy
- **D) Incorrect:** A learning-rate problem affects the optimisation trajectory itself; it would not vanish the moment dropout is disabled at prediction time

**Recommended solution:**
1. Wrap validation in `model.eval()` and `torch.no_grad()`; return to `model.train()` for training steps
2. Re-run validation — accuracy should rise to the ~85% level and become stable
3. Only then tune the dropout rate, judging overfitting from the (now trustworthy) train-validation gap

**Key learning points:**
- Dropout must be active only during training; evaluation uses the full network
- Low *and noisy* validation metrics are a classic signature of stochastic layers (dropout) left on at prediction time
- Framework mode switches (`model.train()` / `model.eval()`) exist precisely to toggle this behaviour — custom forward passes must respect them
