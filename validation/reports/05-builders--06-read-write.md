# Validation Report: 05-builders--06-read-write

## Summary

| Variant | PASS | FIX | REJECT | Total |
|---------|------|-----|--------|-------|
| Free    | 8    | 0   | 2      | 10    |
| Pro     | 0    | 0   | 0      | 0     |
| **Total** | **8** | **0** | **2** | **10** |

## Per-Question Results

| Question File | Variant | Verdict | Issue Summary |
|---------------|---------|---------|----------------|
| question_01_foundational_easy.md | Free | PASS | Clean |
| question_02_foundational_easy.md | Free | PASS | Clean |
| question_03_foundational_easy.md | Free | PASS | Clean |
| question_04_application_medium.md | Free | PASS | Clean (refuted unpacking claim) |
| question_05_application_medium.md | Free | PASS | Clean |
| question_06_application_medium.md | Free | PASS | Clean |
| question_07_application_medium.md | Free | PASS | Clean |
| question_08_synthesis_hard.md | Free | PASS | Minor: missing citation guidance for chapter examples |
| question_09_synthesis_hard.md | Free | REJECT | Critical: inaccurate TensorFlow/JAX examples; unsubstantiated performance claims |
| question_10_coding_exercise.md | Free | REJECT | Critical: invalid timestamp logic; hardcoded model constructor |

## Rejected Questions

### question_09_synthesis_hard.md

**Critical Issues:**

1. **TensorFlow I/O Example Inaccuracy (Major)**
   - The code uses `np.save()` and `np.load()` to represent TensorFlow's I/O approach, but TensorFlow uses `tf.saved_model.save()` or `keras.Model.save()` for model persistence.
   - **Suggested Fix:** Replace with proper TensorFlow SavedModel format:
     ```python
     tf.saved_model.save(model, 'model_dir')
     loaded_model = tf.saved_model.load('model_dir')
     ```

2. **JAX/Flax Conflation (Major)**
   - The code uses `checkpoints.save_checkpoint()` from the Flax library but labels it as JAX. This confuses which library provides which functionality.
   - **Suggested Fix:** Clarify as 'JAX (via Flax)' or provide a pure JAX example using standard serialization methods.

3. **Unsubstantiated Performance Claims (Major)**
   - Storage size and speed claims (e.g., 'MXNet: 80MB (most compact binary format)', 'MXNet: Fastest loading') lack empirical basis, model architecture specifications, or compression settings.
   - **Suggested Fix:** Qualify with language like 'typically', 'in many cases', or add a note: 'These figures are approximate and vary based on model complexity, compression settings, and hardware configurations.'

---

### question_10_coding_exercise.md

**Critical Issues:**

1. **Invalid Timestamp Generation (Critical)**
   - Lines 214 and 221 use `torch.randint(0, 1000000, (1,)).item()` to generate timestamps, producing random integers instead of actual time values. This defeats version tracking.
   - **Suggested Fix:** Replace with:
     ```python
     import time
     'timestamp': time.time()
     ```

2. **Hardcoded Model Constructor (Major)**
   - Line 117 hardcodes `model.__class__(10, 20, 5)` assuming the model constructor takes exactly three arguments. This breaks generality for models with different architectures.
   - **Suggested Fix:** Pass architecture information as a parameter or introspect the model. For example:
     ```python
     def save_model_safely(model, filepath, model_class=None, *model_args):
         ...
         if model_class:
             reconstructed = model_class(*model_args)
     ```

---

## Questions Needing Fixes

None. All issues identified are in rejected questions (no FIX verdicts).

---

## Wording and Artifacts

**Minor Issue in question_08_synthesis_hard.md:**
- The question asks students to 'provide specific examples from the chapter' but the expected answer does not model how to cite specific chapter sections or pages.
- **Suggested Fix:** Add guidance like 'and cite specific sections where these concepts appear' or include chapter section references in the expected answer.

---

## Cross-Set Analysis

Only one variant present in this topic; free-vs-pro comparison not applicable.

---

## Reviewer Claims Verification

1 reviewer claim was refuted during verification: the claim that unpacking `torch.load()`'s return value would fail (question_04_application_medium.md). Python list unpacking works correctly when torch.load() returns a 3-element list.

