# Validation Report: 04-mlp--02-mlp-implementation

## Summary

This validation report assesses 20 questions across free and pro tiers for the deep-learning course topic "MLP Implementation" (Chapter 4, Section 2 of d2l.ai). The report covers code validity, answer correctness, clarity, self-containment, and pedagogical soundness.

### Verdict Summary

| Overall | PASS | FIX | REJECT |
|---------|------|-----|--------|
| **Total (20)** | 16 | 2 | 2 |
| **Free (10)** | 8 | 0 | 2 |
| **Pro (10)** | 8 | 2 | 0 |

## Per-Question Verdicts

| File | Variant | Verdict | Issue Summary |
|------|---------|---------|----------------|
| question_01_foundational.md | free | PASS | Clean |
| question_02_foundational.md | free | PASS | Clean |
| question_03_foundational.md | free | PASS | Clean |
| question_04_application.md | free | PASS | Clean |
| question_05_application.md | free | REJECT | Critical: `self.num_inputs` undefined in forward method; Ambiguous input format assumption; Error 4 misclassified |
| question_06_application.md | free | PASS | Clean |
| question_07_application.md | free | PASS | Clean |
| question_08_synthesis.md | free | PASS | Clean |
| question_09_synthesis.md | free | PASS | Clean |
| question_10_coding.md | free | REJECT | Critical: Expected parameter count 669,450 vs calculated 535,818 (off by 133,632) |
| question_01_foundational.md | pro | PASS | Clean |
| question_02_foundational.md | pro | PASS | Clean |
| question_03_foundational.md | pro | PASS | Clean |
| question_04_application.md | pro | PASS | Clean |
| question_05_application.md | pro | PASS | Clean |
| question_06_application.md | pro | PASS | Clean |
| question_07_application.md | pro | FIX | Minor: Vague reference to "patterns observed from the chapter" |
| question_08_synthesis.md | pro | PASS | Clean |
| question_09_synthesis.md | pro | PASS | Clean |
| question_10_coding.md | pro | FIX | Major: Inconsistent bug labeling (Bug 4 mislabeled); contradicts answer explanation |

---

## Rejected Questions

### Free Question 05: MLP Implementation Error Identification

**File:** `/Users/adavydenko/Projects/d2l-questionaire/04-chapter_multilayer-perceptrons/02-mlp-implementation/questions/free/question_05_application.md`

**Verdict:** REJECT

**Critical Issues:**

1. **Code Validity (Critical):** The corrected code uses `self.num_inputs` in the forward method (line 63: `X = X.reshape((-1, self.num_inputs))`) but this attribute is never initialized in the `__init__` method. This will crash with `AttributeError: 'CorrectedMLP' object has no attribute 'num_inputs'`.
   - **Suggested Fix:** Add `self.num_inputs = num_inputs` in `__init__` after `self.save_hyperparameters()`.

2. **Answer Correctness (Major):** Error 3 (Missing Input Reshaping) assumes input data arrives in 2D image format (batch, height, width). However, d2l.ai's standard practice pre-flattens image data in the DataLoader before passing to the model. The question does not specify input format, making this error identification ambiguous.
   - **Suggested Fix:** Clarify in the question: "Assume input X arrives in shape (batch_size, height, width, channels) for raw images" or remove Error 3 if working with pre-flattened data per d2l.ai convention.

3. **Answer Correctness (Minor):** Error 4 (Missing save_hyperparameters) is presented as a functional error but is actually a best-practice for framework compatibility, not a runtime bug. The distinction should be clarified.
   - **Suggested Fix:** Reclassify Error 4 as "Missing Best Practice" or remove it if the focus is debugging runtime failures.

---

### Free Question 10: MLP Parameter Counting Test

**File:** `/Users/adavydenko/Projects/d2l-questionaire/04-chapter_multilayer-perceptrons/02-mlp-implementation/questions/free/question_10_coding.md`

**Verdict:** REJECT

**Critical Issue:**

**Code Validity (Critical):** The expected output (lines 191, 200) claims total parameters = 669,450, but the manual calculation in test code (lines 173-177) yields:
- (784 × 512 + 512) + (512 × 256 + 256) + (256 × 10 + 10)
- = 401,920 + 131,328 + 2,570
- = **535,818 parameters**

The discrepancy of 133,632 parameters will cause test failures or confusion. The architecture 784 → 512 → 256 → 10 has 535,818 parameters, not 669,450.

**Suggested Fix:** Correct expected_params calculation and expected output sections to show 535,818. Alternatively, verify if a different architecture was intended and update both test code and expected output to match.

---

## Questions Needing Fixes

### Pro Question 07: Framework Comparison (Application)

**File:** `/Users/adavydenko/Projects/d2l-questionaire/04-chapter_multilayer-perceptrons/02-mlp-implementation/questions/pro/question_07_application.md`

**Verdict:** FIX

**Issue:**

**Self-Containment (Minor):** The question references "patterns observed from the chapter" but does not specify which chapter sections demonstrate each framework's use. While students should know from Chapter 4 that PyTorch is the primary framework, the reference is vague and tests recall of chapter content rather than deep-learning concepts.

**Suggested Fix:** Clarify the reference: "Based on the frameworks demonstrated in Chapter 4 (PyTorch primary implementation, with TensorFlow and JAX as alternatives)..." or explicitly state which section shows each framework usage.

---

### Pro Question 10: MLP Optimization Bug Identification

**File:** `/Users/adavydenko/Projects/d2l-questionaire/04-chapter_multilayer-perceptrons/02-mlp-implementation/questions/pro/question_10_coding.md`

**Verdict:** FIX

**Issues:**

1. **Clarity (Major):** Bug 4 is inconsistently labeled. The buggy code comment says "Bug 4: Incorrect dataset setup" (line 46), but the answer key renames it "Bug 4: Missing Model Registration with Optimizer" (line 119) and then admits "This actually works, but the real bug is in parameter initialization." This creates confusion about what the actual bugs are.
   - **Suggested Fix:** Remove or relabel Bug 4. The dataset setup is correct. Either:
     - List only 4 actual bugs (Parameters not registered, missing data preprocessing, missing activation, biases initialized randomly), or
     - Clarify in the question: "Identify at least 4 bugs in the code below (note: some comments may be misleading)."
     - Ensure the code comment numbers match the answer key.

2. **Metadata (Minor):** The question asks students to "Identify at least 4 bugs" and buggy code has 5 labeled bug comments, but the answer key identifies only 4 actual bugs (since Bug 4 "wasn't actually a bug"). This inconsistency may confuse students about whether they should find 4 or 5 bugs.
   - **Suggested Fix:** Update the question or code comments to clarify the number of bugs students should identify.

---

## Wording and Artifacts

### Recurring Minor Issues

1. **Vague Chapter References:** Questions sometimes reference "the chapter" or "patterns from the chapter" without specifying section numbers or explicit context. This can make questions test text recall rather than conceptual understanding (Pro Q7, Free Q4).

2. **Implicit Input Format Assumptions:** Several coding questions assume specific input data shapes (image tensors vs. pre-flattened vectors) without explicitly stating them in the problem (Free Q5, Free Q10).

3. **Best Practice vs. Functional Bugs:** Some questions conflate missing best-practices (like `save_hyperparameters()`) with actual runtime bugs, creating ambiguity for students learning to distinguish between code smells and critical errors (Free Q5, Pro Q10).

### Non-Issues (Refuted Claims)

During verification, 3 reviewer claims were refuted:

- **Free Q3:** Reviewer claimed the question tests text recall of section numbers. **Refutation:** The question itself does not ask for section numbers—they appear only in the instructor answer key, not the student-facing question. The question tests conceptual understanding of training procedures.

- **Free Q4:** Reviewer claimed Part B requires students to recall a specific textbook assertion about powers of 2. **Refutation:** While the question attributes a claim to the chapter, students can answer using fundamental computer architecture principles (memory alignment, cache efficiency, SIMD operations) that are independent of the specific textbook statement.

- Both claims were instances of confusing answer-key context with student-facing question content.

---

## Cross-Set Analysis: Free vs. Pro Question Sets

### (1) OVERLAP

The two sets cover largely different questions with minimal direct duplication:

- **Q1:** Free tests basic MLP parameter counting (2W+2b); Pro tests conceptual difference between MLPs and linear models. Different angles on foundational understanding.
- **Q2:** Free tests ReLU implementation fill-in-blank; Pro tests bias initialization knowledge (true/false). Both foundational but distinct concepts.
- **Q3:** Free tests training loop equivalence (true/false); Pro tests recall of specific architecture specs (fill-in-blank). Different cognitive demands.

**Moderate overlap candidates:**
- Free Q4-Q6 (Application) and Pro Q4-Q7 (Application/Medium) both address forward pass mechanics, implementation comparison, and hyperparameter effects, but with different question formats and emphasis.
- Free Q8-Q9 (Synthesis/Hard) and Pro Q8-Q9 (Synthesis/Hard) both tackle production design and optimization, but cover different specific scenarios.

No clear duplicate pairs; sets emphasize different aspects of the same topics.

### (2) GAPS

**Free set gaps:**
- Lacks recall/definition questions on basic terminology and specifications
- Limited to testing understanding; few straightforward factual recall items
- No framework comparison discussion (PyTorch vs TensorFlow vs JAX vs MXNet)

**Pro set gaps:**
- Lacks deep theoretical analysis of gradient flow and backpropagation mechanics
- Missing production-scale system design (real-time inference, mobile deployment)
- No detailed coding implementation exercise (Free Q10 includes complete implementation + testing)
- Thinner on computational complexity and NP-hardness discussions

**Both sets lack:**
- Discussion of advanced techniques (batch normalization, advanced initialization schemes beyond basic)
- Multi-dataset or domain transfer scenarios beyond hypothetical exercises
- Specific failure mode analysis or edge cases

### (3) COMPARISON

**Pro set is stronger overall.** It provides better foundational scaffolding through explicit recall questions (Q2-Q3), uses scenario-based format across application questions, and includes a framework comparison (Q7) that bridges theory and practice. The synthesis questions (Q8-Q9) focus on real-world system design trade-offs with rubric-based grading. **Free set excels in theoretical depth**, offering gradient flow analysis, optimization landscape complexity, and computational complexity theory rarely seen in introductory materials. Its coding exercise (Q10) is more comprehensive with testing methodology, making it superior for practical hands-on learning. The sets complement each other: Pro is better structured for learners building foundational understanding; Free is better for deep technical comprehension and implementation skills.

---

## Verification Note

3 reviewer claims were refuted during adversarial verification (Free Q3, Free Q4, and one related refutation on the distinction between answer-key context and student-facing questions).
