# Question 4

**Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Understand why the softmax activation is omitted from the concise softmax regression model definition

## Question Text

In the concise PyTorch implementation of softmax regression, an explicit `nn.Softmax()` layer is intentionally left out of the model's `nn.Sequential` definition. What is the primary reason for this design choice?

A) PyTorch applies the softmax automatically inside `nn.LazyLinear`, so adding it again would cause an error  
B) Softmax is numerically unstable on its own; combining the log-softmax with the negative log-likelihood is handled more stably inside `nn.CrossEntropyLoss`  
C) Omitting softmax speeds up training by roughly 2x because it avoids an extra forward-pass operation  
D) The `nn.Flatten` layer implicitly normalizes the outputs to sum to 1, making softmax redundant  

## Correct Answer
B) Softmax is numerically unstable on its own; combining the log-softmax with the negative log-likelihood is handled more stably inside `nn.CrossEntropyLoss`

## Detailed Explanation

**Correct Answer (B):** `nn.CrossEntropyLoss` in PyTorch internally computes `log_softmax` followed by `nll_loss`. By passing raw logits directly to the loss function, PyTorch can use the numerically stable log-sum-exp trick, avoiding the risk of overflow or underflow that arises when computing `exp(z_i)` explicitly for large or very negative logit values. This is why the model outputs logits, not probabilities.

**Why other options are incorrect:**
- A) `nn.LazyLinear` is a plain linear (affine) transformation; it applies no activation of any kind. Stacking `nn.Softmax()` after it would not raise an error but would produce incorrect gradients when paired with `nn.CrossEntropyLoss`.
- C) The performance benefit of fusing log-softmax with the loss is about numerical correctness, not a 2x speed-up.
- D) `nn.Flatten` only reshapes the tensor; it performs no normalization or probability computation.

**Reference to Material:** The chapter notes that "the softmax and its log are fused into the loss function for numerical stability" when using the concise implementation with `nn.CrossEntropyLoss`.

## Estimated Time to Answer
2 minutes

## Related Concepts/Topics
- Numerical stability in deep learning
- CrossEntropyLoss vs. Softmax + NLLLoss
- Logits vs. probabilities
- PyTorch loss function design