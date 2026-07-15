# Validation Report: 05-builders--02-parameters

## Summary

This topic contains **12 questions** across the parameters chapter. The validation identified **6 passing questions**, **1 requiring fixes**, and **5 requiring rejection** due to critical defects.

| Verdict | Free | Pro | Total |
|---------|------|-----|-------|
| PASS    | 6    | 0   | 6     |
| FIX     | 1    | 0   | 1     |
| REJECT  | 5    | 0   | 5     |

---

## Per-Question Results

| File | Variant | Verdict | Issue Summary |
|------|---------|---------|----------------|
| question_01_foundational.md | free | PASS | Clean |
| question_02_foundational.md | free | PASS | Clean |
| question_03_foundational.md | free | PASS | Clean |
| question_04_foundational.md | free | PASS | Clean |
| question_05_application.md | free | PASS | Clean |
| question_06_application.md | free | REJECT | Network architecture mismatch: solution implements 50→50 layers but problem specifies 50→30 |
| question_07_application.md | free | FIX | Minor wording issue with escaped quotes in docstring |
| question_08_application.md | free | REJECT | Claims parameter sharing memory reduction but implements no actual sharing |
| question_09_application.md | free | PASS | Clean |
| question_10_synthesis_analysis.md | free | REJECT | Hash collision vulnerability in tensor content-based parameter sharing |
| question_11_synthesis_analysis.md | free | REJECT | Comprehensive framework analysis exceeds chapter scope; goes beyond parameter basics |
| question_12_coding_exercise.md | free | REJECT | Multiple code validity issues: torch.mm dimension constraints, undefined _create_param_hook() method, naive trend detection |

---

## Rejected Questions

### Question 06 (free/question_06_application.md)

**Critical Issues:**

1. **Answer Correctness (Critical):** The SimpleSharedNet implementation does not match the stated requirements. The problem specifies: first hidden layer 100→50, second hidden layer 50→30, third hidden layer 30→50 (shared with first). But the solution shows layer_1(100→50), then shared_layer(50→50), layer_2(50→50), then shared_layer(50→50) again. The architecture is fundamentally different—layer 2 outputs 50, not 30, so layer 3 does not operate on the correct input dimensions. The code solves a different problem than stated.

2. **Explanation Consistency (Critical):** The problem statement asks for a network where the first and third hidden layers share parameters (with input/output 100→50 and 30→50 respectively). The solution instead shares two 50→50 layers. This contradicts the stated requirement, making the solution inconsistent with the question.

**Suggested Fix:** Either modify the code to match the stated architecture (including the transform layer to make dimensions compatible), or revise the problem statement to match the simplified shared_layer approach. Ensure the problem description and solution architecture are aligned.

---

### Question 08 (free/question_08_application.md)

**Critical Issues:**

1. **Answer Correctness (Critical):** The question asks to 'reduce memory usage by implementing parameter sharing where possible,' but the provided solution does not achieve any actual memory reduction. The code creates separate shared_256_transform and shared_128_transform layers that are not shared with anything—they are just individually named layers. The solution itself admits 'we can't directly share between layers with different dimensions' but then fails to identify any layers that CAN be shared. No actual parameter sharing optimization is demonstrated.

2. **Explanation Consistency (Critical):** The Tasks section promises to 'Calculate the memory savings achieved by parameter sharing' and 'Identify which layers can share parameters,' but the solution does neither. It identifies layers as candidates, then contradicts itself by saying sharing is not possible, then presents code with no actual sharing and no memory savings calculation.

**Suggested Fix:** Either (a) modify the network architecture to have layers with identical dimensions that can genuinely share parameters (e.g., two 256→256 layers or two 128→128 layers), or (b) admit that meaningful parameter sharing is not possible in this architecture and revise the question to ask for a different optimization (e.g., quantization, pruning). Include an actual parameter count comparison showing memory savings.

---

### Question 10 (free/question_10_synthesis_analysis.md)

**Critical Issues:**

1. **Answer Correctness (Critical):** The EdgeParameterStorage._compute_tensor_hash() method (lines 108-109) produces hash collisions. It computes a hash based only on tensor shape and the sum of the first 5 elements: `f"{tensor.shape}_{tensor.flatten()[:5].sum().item():.6f}"`. Two tensors with the same shape and similar initial values will hash to the same key and incorrectly share parameters. For example, tensors [[1,1,1], [1,1,1]] and [[1.0000001, 1, 1], [1, 1, 1]] would hash to the same value despite being different. This breaks the automatic sharing mechanism.

**Suggested Fix:** Implement a proper hash function using a cryptographic hash (e.g., hashlib with tensor serialization) or use tensor identity/object id instead of value-based hashing. Alternatively, remove automatic sharing by tensor content and only allow explicit sharing via share_group parameter.

---

### Question 11 (free/question_11_synthesis_analysis.md)

**Critical Issues:**

1. **Metadata (Critical):** File is labeled as a 'Question' but contains a complete model answer (312 lines). Question should ask students to analyze something; this section tells them how to analyze. The structure should have a brief question prompt followed by a separate answer section, not a comprehensive analysis presented as the answer to an implicit question.

2. **Self-Containment (Major):** The question asks students to justify their analysis 'with evidence from the chapter material' (line 29), but the chapter topic is 'Parameters' in a deep learning foundations course using d2l.ai. This comprehensive comparative framework analysis (JAX functional paradigms, MXNet symbolic execution philosophy, TensorFlow graph centric design, 2025-2030 evolution predictions) goes far beyond what a chapter on parameter basics would cover. The question tests trivia about framework design philosophy rather than parameter management concepts from the course.

3. **Answer Correctness (Major):** The provided analysis makes several empirical claims without clear grounding in the parameters chapter: line 215 ranks 'Memory Leaks: High (manual gradient management)' for PyTorch vs Low for JAX is debatable and oversimplified; lines 263-278 predict framework convergence patterns and evolution timelines (2025-2030) that are speculative, not grounded in established deep learning literature or the chapter material.

4. **Clarity (Minor):** The 'Your Research Task' section (lines 20-29) lists five dimensions to analyze but doesn't specify expected length, depth, structure, or weighting. Students wouldn't know if a 1-page or 10-page response is expected, or whether their answer should match the five-part structure provided in the answer.

---

### Question 12 (free/question_12_coding_exercise.md)

**Critical Issues:**

1. **Code Validity (Critical):** Part B, line 245: `output = torch.mm(x, weight.t()) + bias` uses torch.mm which only supports 2D matrices. The docstring does not restrict x to 2D, and the test function (line 589) passes batched 2D input which happens to work, but conceptually torch.mm will fail for 3D+ batches. Should use torch.matmul() or @ operator instead: `output = x @ weight.t() + bias`

2. **Code Validity (Critical):** Part C, line 443: Method calls `self._create_param_hook(name)` but this method is never defined in the class. The hook creation logic exists in _register_hooks() (lines 360-370) but is not extracted as a reusable method. This will cause AttributeError when add_dynamic_parameter() is called. Either define _create_param_hook() or refactor to reuse the hook creation code.

3. **Code Validity (Major):** Part C, line 476: Trend detection `'increasing' if norms[-1] > norms[0] else 'decreasing'` only compares first and last norms, ignoring the intervening values. This can be misleading (e.g., norm goes up, down, then up again is marked 'increasing'). Should compute a proper trend metric like linear regression slope or moving average.

---

## Questions Needing Fixes

### Question 07 (free/question_07_application.md)

**Confirmed Issues:**

1. **Wording (Minor):** Line 126 contains escaped quotes in the docstring (`\"Pretty print...`) which are unnecessarily escaped in a regular string. Should use plain quotes or triple-quoted strings.

**Suggested Fix:** Change line 126 from the current docstring with escaped quotes to use proper Python docstring formatting.

---

## Wording and Artifacts

- **Escaped Quotes (Q07):** Minor docstring formatting issue using unnecessary escape sequences in regular strings rather than proper Python formatting.

---

## Cross-Set Analysis

Only one variant (free) present in this topic; free-vs-pro comparison not applicable.

---

## Verification Notes

During adversarial verification, **5 reviewer claims were refuted**:
- (Q07) Claim about MXNet branch parameter shape handling was refuted; ternary conditional correctly handles None values
- (Q12) Two claims about parameter registration via setattr() were refuted; PyTorch correctly tracks parameters added this way
- (Q12) Claim about memory efficiency formula was refuted; formula produces correct results for the specific use case
- (Q12) Claim about self-containment was refuted; standalone exercises are valid alongside chapter-specific questions
