# Validation Report: 01-preliminaries--07-probability

## Summary

**Total Questions: 32**
| Status | Free | Pro | Total |
|--------|------|-----|-------|
| PASS | 13 | 13 | 26 |
| FIX | 1 | 2 | 3 |
| REJECT | 2 | 1 | 3 |

## Per-Question Status

| File | Variant | Verdict | Issue Summary |
|------|---------|---------|----------------|
| question_01_foundational.md | free | PASS | Clean |
| question_02_foundational.md | free | PASS | Clean |
| question_03_foundational.md | free | PASS | Clean |
| question_04_foundational.md | free | PASS | Clean |
| question_05_application.md | free | PASS | Clean |
| question_06_application.md | free | PASS | Clean |
| question_07_application.md | free | PASS | Clean |
| question_08_application.md | free | PASS | Clean |
| question_09_application.md | free | PASS | Minor clarity issue on conservative estimate justification |
| question_10_application.md | free | PASS | Clean |
| question_11_application.md | free | PASS | Clean |
| question_12_synthesis.md | free | PASS | Clean |
| question_13_synthesis.md | free | FIX | Self-containment issue (requires sensor fusion knowledge) + markdown formatting error |
| question_14_synthesis.md | free | PASS | Clean (refuted: self-containment claim) |
| question_15_coding.md | free | REJECT | Syntax errors in model solution code (lines 283, 288) |
| question_16_coding.md | free | REJECT | Corrupted string escaping in example (lines 434-437) + parameter naming inconsistency |
| question_01_foundational.md | pro | PASS | Clean |
| question_02_foundational.md | pro | PASS | Clean |
| question_03_foundational.md | pro | PASS | Clean |
| question_04_foundational.md | pro | PASS | Clean |
| question_05_foundational.md | pro | PASS | Clean |
| question_06_application.md | pro | REJECT | Critical arithmetic error in Part A (P(D=1) calculation) |
| question_07_application.md | pro | PASS | Clean |
| question_08_application.md | pro | PASS | Clean |
| question_09_application.md | pro | PASS | Clean |
| question_10_application.md | pro | PASS | Clean |
| question_11_application.md | pro | PASS | Clean |
| question_12_synthesis.md | pro | PASS | Clean |
| question_13_synthesis.md | pro | FIX | Unverified claim about D2L.ai chapter content |
| question_14_synthesis.md | pro | PASS | Clean |
| question_15_coding.md | pro | PASS | Clean |
| question_16_coding.md | pro | FIX | Underestimated time allocation (15 min vs 30-45 min realistic) |

## Rejected Questions

### free/question_15_coding.md
**Verdict: REJECT**

**Critical Issue: Code Validity**
- **Severity:** Critical
- **Description:** Syntax errors in the model solution code prevent execution. Line 283 has a trailing backslash continuation character before a blank line, which will cause `SyntaxError`. Line 288 has malformed string with literal escape sequences (`\\"__main__\\"` and `\\n` as text), causing a syntax error.
- **Suggested Fix:** Remove the trailing backslash on line 283. On line 288, use proper Python syntax: `if __name__ == "__main__":` on its own line with properly indented code following.

### free/question_16_coding.md
**Verdict: REJECT**

**Critical Issue: Code Validity**
- **Severity:** Critical
- **Description:** Lines 434-437 in the example usage section contain corrupted string escaping with embedded literal `\n` and escaped quotes mixed into the Python code block. This cannot be parsed as valid Python. The example shows malformed syntax that students copying the code would receive non-functional code.
- **Suggested Fix:** Reformat lines 435-438 with proper Python syntax. Remove literal escape sequences and use proper markdown formatting without embedded `\\n` characters.

**Minor Issue: Wording**
- **Severity:** Minor
- **Description:** Parameter naming inconsistency: function signature declares `plot_predictions_with_uncertainty(..., true_function, ...)` but the example call passes `true_test`. This creates confusion for students.
- **Suggested Fix:** Use consistent naming throughout (e.g., rename parameter to `true_test` or update the variable in the example to match).

### pro/question_06_application.md
**Verdict: REJECT**

**Critical Issue: Answer Correctness**
- **Severity:** Critical
- **Description:** Critical arithmetic error in Part A. The calculation shows P(D=1) = 0.00199700 (≈0.2%) but the answer header incorrectly labels this as '0.011485 or 1.1485%'—off by a factor of ~5.75. The calculation 0.00149775 + 0.00049925 = 0.00199700 is correct, but the stated answer is wrong. This error propagates to Part B, making P(H=1|D=1) ≈ 0.1306 (13.06%) incorrect; the correct answer using P(D=1) = 0.002 would be ~0.749 or 74.9%.
- **Suggested Fix:** Recalculate with correct arithmetic. Either verify original given probabilities are correct (0.0015 for prevalence is atypical; typical HIV prevalence is 0.15%, i.e., 0.0015), or correct the answer header to 0.002. Then recalculate Part B using the correct P(D=1) value.

## Questions Needing Fixes

### free/question_13_synthesis.md
**Verdict: FIX**

**Major Issue: Self-Containment**
- **Severity:** Major
- **Description:** Question requires expertise in sensor fusion, Kalman filtering, particle filtering, and autonomous vehicle system design that extends significantly beyond d2l.ai Chapter 7 (Probability fundamentals). Students who studied only the probability chapter lack prerequisites for this complex engineering problem. The model answer introduces specialized knowledge: Kalman filtering variants (EKF, UKF), particle filters, sensor fusion domain expertise, GPS technical details, and advanced inference methods beyond basic probability.
- **Suggested Fix:** Either (1) reduce scope to focus narrowly on probability concepts (e.g., Bayesian inference for a single sensor, or basic uncertainty propagation), or (2) move this to a capstone/systems design course after students study control theory and sensor fusion, or (3) add prerequisites/resources teaching the missing domain knowledge.

**Minor Issue: Wording**
- **Severity:** Minor
- **Description:** Markdown formatting error on line 3-4: `**Question Type:** Complex Design Problem  \n**Learning Objective:**` has a literal `\n` escape sequence instead of a proper line break.
- **Suggested Fix:** Remove the `\n` character and use proper markdown line breaks.

### pro/question_13_synthesis.md
**Verdict: FIX**

**Minor Issue: Self-Containment (Unverified Reference)**
- **Severity:** Minor
- **Description:** The opening states 'The D2L.ai chapter mentions that expectation and variance calculations connect to Markowitz portfolio theory' without verifying this is actually in Chapter 07. This assumes a connection that may not be present in the text.
- **Suggested Fix:** Either verify this claim matches the d2l.ai material and cite the specific section, or rephrase to: 'In this course, we apply the expectation and variance concepts to Markowitz portfolio theory...' to make clear you're making the connection pedagogically rather than claiming it's in the chapter.

### pro/question_16_coding.md
**Verdict: FIX**

**Minor Issue: Metadata**
- **Severity:** Minor
- **Description:** Estimated time of 15 minutes appears significantly underestimated for an 11-point problem involving debugging multiple classes, analyzing convergence patterns, and implementing a new estimator with error handling. Realistically this is a 30-45 minute exercise.
- **Suggested Fix:** Increase 'Estimated Time' from 15 minutes to 30-45 minutes to better reflect scope across Parts A, B, and C.

## Wording and Artifacts

**Recurring Minor Issues:**
1. **Markdown Escape Sequences:** Two free questions (13, 16) contain literal `\n` escape sequences in markdown where proper line breaks are needed. These should be replaced with actual line breaks or removed entirely.
2. **Unclear Justifications:** free/question_09 presents a conservative estimate (2500 test cases) that jumps from a calculated value (1275) without clear justification. The rule of thumb or reasoning for this adjustment could be more explicit.
3. **Parameter Naming:** free/question_16 has a parameter name mismatch (`true_function` vs `true_test`) that creates minor cognitive load for students.

## Cross-Set (Free vs Pro) Analysis

### (1) OVERLAP - Pairs Testing Similar Content

- Bayes' theorem application: free/question_05 (spam detection) and pro/question_06 (HIV testing)
- Basic probability calculations: free/question_01 (frequentist interpretation) overlaps with pro/question_01 (probability vs statistics distinction) and pro/question_02 (frequentist vs Bayesian)
- Independence definition: free/question_03 and pro/question_04 both test independence formulas
- Variance/uncertainty: free/question_10 (covariance matrix) overlaps with pro/question_08 (variance calculation)
- Conditional independence: free/question_07 and pro/question_09 both analyze conditional independence effects
- Joint probability and marginalization: free/question_08 and pro/question_07 cover similar concepts with different scenarios
- Central limit theorem/Law of Large Numbers: free/question_09 and free/question_11 both cover sampling and convergence; pro/question_15 coding overlaps with free/question_15 on simulation

### (2) GAPS - Notable Coverage Gaps

- Free set lacks explicit coverage of probability vs statistics distinction (foundational concept)
- Free set missing structured treatment of multiple random variables and their interactions
- Pro set has weaker coverage of basic definition-recall questions compared to free
- Neither set adequately covers tail risk, rare events, or non-normal distributions
- Limited explicit treatment of correlation structures and their practical ML implications
- Missing explicit portfolio optimization applications despite D2L mentioning Markowitz theory
- Insufficient coverage of time-series and sequential dependencies

### (3) COMPARISON - Overall Strengths

The pro set is stronger overall, offering deeper theoretical rigor and more sophisticated applications. While the free set provides solid foundational coverage with practical coding exercises, the pro set demonstrates superior pedagogical design through explicit probability-statistics distinctions, structured multi-part problems testing synthesis (Questions 12-14), and explicit linkage to real-world ML systems (fraud detection, autonomous vehicles, portfolio theory). The pro set's emphasis on conditional independence violations and bias analysis reflects modern ML concerns that the free set underemphasizes.

## Verification Summary

**Reviewer Claims Refuted During Verification: 1**

One self-containment claim against free/question_14 was refuted. The question was criticized for requiring knowledge of foundation models and scaling laws beyond Chapter 7, but verification showed the prompt is structured as open-ended analysis allowing answers grounded in core probability and deep learning concepts familiar to 3rd-year students in 2026, without strict requirements for cutting-edge research knowledge.
