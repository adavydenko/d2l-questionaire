# Validation Report: 01-preliminaries--05-calculus

## Summary

Validation of deep-learning course topic "01-preliminaries--05-calculus" across free and pro question sets.

| Variant | Total | PASS | FIX | REJECT |
|---------|-------|------|-----|--------|
| Free    | 12    | 8    | 1   | 3      |
| Pro     | 15    | 13   | 2   | 0      |
| **Total** | **27** | **21** | **3** | **3** |

---

## Per-Question Validation Results

| File | Variant | Verdict | Issue Summary |
|------|---------|---------|----------------|
| question_01_foundational.md | Free | PASS | Clean |
| question_02_foundational.md | Free | PASS | Clean |
| question_03_foundational.md | Free | PASS | Clean |
| question_04_foundational.md | Free | PASS | Clean |
| question_05_application.md | Free | FIX | Vague chapter references lack explicit context for self-containment |
| question_06_application.md | Free | PASS | Clean |
| question_07_application.md | Free | REJECT | Answer key (-0.245) contradicts shown calculation (0.000636) |
| question_08_application.md | Free | PASS | Clean |
| question_09_synthesis.md | Free | PASS | Clean |
| question_10_synthesis.md | Free | PASS | Clean |
| question_11_coding.md | Free | REJECT | Expected output mathematically incorrect; gradients should be [1.2, -0.6, 0.6] not [-0.768, 0.384, 0.384] |
| question_12_coding.md | Free | REJECT | NameError at runtime; loss_history not passed to visualize_results(); chain rule implementation incomplete |
| question_01.md | Pro | PASS | Clean |
| question_02.md | Pro | PASS | Clean |
| question_03.md | Pro | FIX | LaTeX escape sequences malformed in formula ({x}\\_{i}) |
| question_04.md | Pro | PASS | Clean |
| question_05.md | Pro | PASS | Clean |
| question_06.md | Pro | PASS | Clean |
| question_07.md | Pro | PASS | Clean |
| question_08.md | Pro | PASS | Clean |
| question_09.md | Pro | PASS | Clean |
| question_10.md | Pro | PASS | Clean |
| question_11.md | Pro | FIX | Multiple false starts and uncertain recalculations in explanation; should present single clean derivation |
| question_12.md | Pro | PASS | Clean |
| question_13.md | Pro | PASS | Clean |
| question_14.md | Pro | PASS | Clean |
| question_15.md | Pro | PASS | Clean |

---

## Rejected Questions

### Free: question_07_application.md
**Verdict:** REJECT  
**Severity:** Critical

**Critical Issues:**
1. **Answer Correctness (Critical)** — Part B marked answer is -0.245, but the detailed explanation calculates 0.000636. The calculation shown does not support the answer key. The note at line 57 acknowledges the discrepancy but leaves it unresolved.
   - **Suggested Fix:** Either correct the answer key to match the shown calculation (0.000636), or recalculate with the revised y value (y=0.9) and update both the answer and explanation consistently.

2. **Explanation Consistency (Critical)** — The detailed explanation (Part B) arrives at approximately 0.000636, which contradicts the marked answer of -0.245. This makes the answer key unreliable.
   - **Suggested Fix:** Resolve the discrepancy between explanation and answer by fully working through the calculation with consistent parameters.

3. **Wording (Minor)** — Line 57 contains meta-commentary ("Note: The expected answer should be negative...") which is inappropriate in a final question document and suggests incomplete drafting.
   - **Suggested Fix:** Remove the meta-commentary and ensure the answer and explanation are finalized before publication.

---

### Free: question_11_coding.md
**Verdict:** REJECT  
**Severity:** Critical

**Critical Issues:**
1. **Answer Correctness (Critical)** — The expected output is mathematically incorrect. For w=[0.5, -0.3, 0.1], x=[2.0, -1.0], y=0.8: prediction = 1.4, error = 0.6, so gradients should be [1.2, -0.6, 0.6], not [-0.768, 0.384, 0.384]. The answer key is factually wrong and will mislead students.
   - **Verification:** Manual calculation and code execution both confirm gradients are [1.2, -0.6, 0.6].

2. **Code Validity (Major)** — The expected output values do not match the output that the provided code would actually produce when executed with the given test data. This breaks the integrity of the answer key.
   - **Verification:** Code execution produces [1.2, -0.6, 0.6], not the stated [-0.768, 0.384, 0.384].

---

### Free: question_12_coding.md
**Verdict:** REJECT  
**Severity:** Critical

**Critical Issues:**
1. **Code Validity (Critical)** — Line 235 in visualize_results() references `loss_history` which is not in scope. The function receives parameters (model, x_train, y_train, x_test, y_test) but loss_history is defined in train_model(). This causes a NameError at runtime and breaks the code completely.
   - **Verification:** The function signature lacks loss_history as a parameter; main() does not pass it to visualize_results().

2. **Answer Correctness (Major)** — The analyze_gradients() function (lines 200-205) incorrectly implements the chain rule. It computes analytical_total by multiplying poly_layer.analytical_gradient(hidden) by model[0].weight, but this does not correctly represent the gradient of the loss w.r.t. x_sample. The comparison between pytorch_grad and analytical_total is mathematically flawed due to inconsistent loss functions and gradient definitions.
   - **Verification:** Proper chain rule requires propagating gradients through all layers in sequence, not multiplying isolated components.

3. **Clarity (Major)** — The gradient analysis section is confusing because it attempts to compare gradients computed from different loss functions (dummy_loss = poly_output.sum() vs. the backward pass). This makes the educational value unclear and the expected behavior ambiguous.
   - **Verification:** The code uses dummy_loss for backprop while training uses MSELoss, creating pedagogical confusion.

---

## Questions Needing Fixes

### Free: question_05_application.md
**Verdict:** FIX  
**Severity:** Major

**Issue:** Self-containment  
Question references 'from the chapter example' and 'shown in the chapter' without sufficient context. While chapter references are normal, the specific function and numerical approximations should be more explicitly stated or verified to align with the actual d2l.ai Chapter 5 (Calculus) content. Students need clear verification that this is indeed the chapter example they studied.

**Suggested Fix:** Add a clarifying note like: 'This is the worked example from d2l Chapter 5, Section X' or reframe as 'Consider the function f(x) = 3x² - 4x. Calculate its derivative...' without the chapter reference if the exact alignment is uncertain. Alternatively, explicitly state that the numerical approximations are provided as supporting context.

---

### Pro: question_03.md
**Verdict:** FIX  
**Severity:** Minor

**Issue:** Wording  
LaTeX formula on line 26 contains unwanted escape sequences: `{x}\\_{i}` appears instead of properly formatted `x_i`. This may render incorrectly in some viewers.

**Suggested Fix:** Replace the mathematical formulation on line 26 to use clean LaTeX: change `{x}\\_{i}` to `x_i` throughout the equation definition.

---

### Pro: question_11.md
**Verdict:** FIX  
**Severity:** Minor

**Issue:** Wording  
Lines 82-102 contain multiple false starts, self-corrections, and uncertain recalculations in the explanation section. While mathematically correct by the end, this shows messy reasoning that should be cleaned up in the answer key.

**Suggested Fix:** Remove the exploratory work and false starts. Present a single, clean derivation: From 2x + 2y + 4 = 0 and 2x + 6y - 6 = 0, subtract to get 4y = 10, so y = 2.5. Then x = -2 - 2.5 = -4.5. Verify and move on.

---

## Wording and Artifacts

Two minor wording issues appear across the question sets:

1. **LaTeX Formatting (Pro Q3):** Escape sequences in mathematical notation (e.g., `{x}\\_{i}`) should be cleaned to standard LaTeX formatting for consistent rendering across viewers.

2. **Explanation Clarity (Pro Q11, Free Q7):** Answer keys should present finalized derivations without meta-commentary, false starts, or acknowledged but unresolved discrepancies. These suggest incomplete drafting and undermine student confidence in the material.

---

## Cross-Set Analysis: Free vs. Pro

### Overlap
- **Free Q1 & Pro Q1:** Both "Foundational - Derivative Definition" (Easy), testing limit-based derivative definition using identical multiple-choice format.
- **Free Q2 & Pro Q2:** Both "Foundational - Common Derivative Rules" (Easy), testing recall of power rule, exponential, constant, and logarithm derivatives.
- **Free Q3 & Pro Q3:** Both "Foundational - Partial Derivatives" (Easy), testing understanding that non-target variables are treated as constants.
- **Free Q4 & Pro Q4:** Both "Foundational - Gradient Vector" (Easy), testing gradient as vector of partial derivatives.
- **Free Q5 & Pro Q6:** Both Application level on computing derivatives of composite functions; Free uses Q(3x²-4x), Pro uses more complex multi-term expression.
- **Free Q6 & Pro Q8:** Both Application level, computing gradients of multivariate functions and their optimization implications.
- **Free Q7 & Pro Q9:** Both Application level, applying chain rule to neural network backpropagation through sigmoid activation.

### Gaps
Free set lacks: (1) Explicit Loss Function Comparison (MSE vs MAE), covered in Pro Q10. (2) Direct Gradient Descent Implementation as algorithm, covered in Pro Q11. (3) ResNet/Skip Connection Analysis, addressed in Pro Q13. (4) Comprehensive Optimization Strategy Design addressing class imbalance/gradient instability (Pro Q14). (5) Numerical Derivative Implementation with convergence analysis (Pro Q15). Free set focuses heavily on synthesis/coding without explicit numerical analysis questions.

### Comparison
The pro set is substantially stronger overall. It maintains all foundational and basic application coverage while adding five critical intermediate/advanced topics (loss comparison, gradient descent iteration, optimization strategies, ResNet gradient flow, numerical methods). Pro questions Q10-Q15 introduce multi-faceted problem-solving, real-world constraints (class imbalance, gradient explosion), and deeper mathematical integration. Free set's questions are well-designed but remain more algorithmic; pro set demands synthesis across calculus, optimization theory, and practical deep learning challenges. For a deep-learning-focused course, pro provides superior breadth and depth.

---

## Verification Summary

During adversarial verification, **5 reviewer claims were refuted** across Free Q8, Q9 and Pro Q8. The refuted claims involved:
- Misunderstandings of vector-valued function gradients and Jacobians in deep learning contexts (Free Q8)
- Incorrect dimensional analysis of Hadamard products and outer products in gradient computations (Free Q9)
- Over-interpretation of notation and pedagogical looseness as mathematical errors (Free Q8, Pro Q8)

All confirmed defects in the REJECT and FIX categories survived verification and remain valid.
