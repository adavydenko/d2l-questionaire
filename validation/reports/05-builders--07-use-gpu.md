# Validation Report: 05-builders--07-use-gpu

## Summary

This report documents the validation results for the deep-learning course topic **05-builders--07-use-gpu**, covering 12 questions across foundational, application, synthesis, and coding difficulty levels.

| Variant | PASS | FIX | REJECT | Total |
|---------|------|-----|--------|-------|
| Free    | 8    | 4   | 0      | 12    |
| Pro     | 0    | 0   | 0      | 0     |
| **Total** | **8** | **4** | **0** | **12** |

## Questions Overview

| File Name | Variant | Verdict | Issue Summary |
|-----------|---------|---------|----------------|
| question_01_foundational.md | free | PASS | Clean |
| question_02_foundational.md | free | FIX | JAX/TensorFlow default device placement factually incorrect |
| question_03_foundational.md | free | PASS | Clean |
| question_04_application.md | free | PASS | Clean |
| question_05_application.md | free | PASS | Clean |
| question_06_application.md | free | FIX | TensorFlow context manager syntax non-standard |
| question_07_application.md | free | PASS | Clean |
| question_08_application.md | free | FIX | Incomplete explanation of non_blocking transfer efficiency |
| question_09_synthesis.md | free | PASS | Clean |
| question_10_synthesis.md | free | PASS | Clean |
| question_11_coding.md | free | PASS | Class dependency and repetitive phrasing (minor) |
| question_12_coding.md | free | FIX | Cross-framework requirement exceeds chapter scope |

## Rejected Questions

No questions were rejected (REJECT = 0).

## Questions Needing Fixes

### Question 2: question_02_foundational.md

**Verdict:** FIX  
**Severity:** Major

**Confirmed Issues:**

1. **answer_correctness** (major)  
   The statement that JAX and TensorFlow may default to GPU is factually incorrect. JAX, like PyTorch, defaults to CPU device placement unless explicitly moved. TensorFlow 2.x with eager execution will auto-place operations on GPU if available, but tensors are not created on GPU by default without explicit device specification. The marked answer (True) contradicts known framework behavior.
   
   **Suggested Fix:**  
   Revise to: "By default, tensors are created on the CPU in PyTorch, MXNet, and JAX. TensorFlow 2.x with eager execution may automatically place operations on GPU if available, but tensor creation still defaults to CPU." Mark as False for the original statement, or reword the statement to be accurate.

2. **explanation_consistency** (major)  
   The explanation claims JAX may default to GPU, which contradicts JAX's actual behavior (CPU default like PyTorch).
   
   **Suggested Fix:**  
   Update explanation to accurately reflect JAX's CPU-first placement strategy.

---

### Question 6: question_06_application.md

**Verdict:** FIX  
**Severity:** Major

**Confirmed Issues:**

1. **code_validity** (major)  
   Option D's TensorFlow syntax is non-standard. The code `with try_gpu(): X = tf.zeros((5, 3))` assumes `try_gpu()` returns a context manager, but standard TensorFlow uses `with tf.device(device_string):` syntax. The question should either clarify that `try_gpu()` is a helper function defined in the chapter, or provide the actual TensorFlow idiom.
   
   **Suggested Fix:**  
   Either (1) add a note that `try_gpu()` is a custom helper function from the chapter, or (2) replace Option D with the standard TensorFlow pattern: `device = try_gpu(); with tf.device(device): X = tf.zeros((5, 3))`

---

### Question 8: question_08_application.md

**Verdict:** FIX  
**Severity:** Minor

**Confirmed Issues:**

1. **explanation_consistency** (minor)  
   Solution B includes the comment 'More efficient device transfer' but doesn't fully explain that the efficiency gain comes from combining `pin_memory=True` in DataLoader setup with `non_blocking=True` in the `.to()` call. Without both, the improvement is incomplete. The code is correct but the explanation could be clearer.
   
   **Suggested Fix:**  
   Revise the comment to: "Efficient async transfer (works with pin_memory=True from DataLoader)" or add a note explaining that pin_memory must be set in DataLoader for non_blocking to be effective.

---

### Question 12: question_12_coding.md

**Verdict:** FIX  
**Severity:** Major

**Confirmed Issues:**

1. **self_containment** (major)  
   The question asks students to implement cross-framework GPU management (PyTorch + TensorFlow), but the d2l.ai chapter 07-use-gpu focuses on PyTorch only. Students are expected to apply TensorFlow GPU concepts not covered in the referenced course material. This violates the assumption that exam questions test understanding of covered material, not external knowledge.
   
   **Suggested Fix:**  
   Either: (1) Narrow the question to PyTorch-only GPU utilities (e.g., "PyTorch Memory Manager"), making it self-contained within the chapter. OR (2) Revise the question preamble to state: "While the chapter focuses on PyTorch, assume you have studied both PyTorch and TensorFlow device management in parallel coursework" to set expectations. OR (3) Add a brief reference section explaining TensorFlow device syntax as preparation.

2. **wording** (minor)  
   The 'Example Output' section shows hardcoded, illustrative numbers that do not correspond to actual outputs from the provided code. This may mislead students about what to expect when they run the code.
   
   **Suggested Fix:**  
   Clarify the section header as 'Example Output (Illustrative):' or move these values to a separate 'Expected Output Format' section with a note: 'Actual values will vary based on hardware and framework versions.' Alternatively, remove the exact numbers and show only the output structure.

---

## Wording and Artifacts

Several minor recurring observations across the question set:

1. **Implicit Dependencies in Coding Questions** (question_11_coding.md)  
   Task 3 references a class defined in Task 2. If tasks are graded independently, clarify whether prior task outputs are assumed available.

2. **Example Output Realism** (question_12_coding.md)  
   Illustrative values in example outputs should be clearly labeled to avoid student confusion about expected results on different hardware.

3. **Framework-Specific Syntax** (question_06_application.md)  
   Custom helper functions used across multiple questions should be explicitly documented or scoped to avoid ambiguity about standard API usage.

---

## Cross-Set Analysis

Only one variant (free) is present in this topic; pro-variant questions are not included. Therefore, a free-vs-pro comparison is not applicable.

---

## Verification Summary

**Reviewer claims refuted during verification:** 2 refuted claims from question_01_foundational.md were determined to be incorrect assertions by the reviewer (claims about GPU performance factor and self-containment were not substantiated by the question content itself).
