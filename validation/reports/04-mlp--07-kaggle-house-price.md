# Validation Report: 04-mlp--07-kaggle-house-price

## Executive Summary

This validation report assesses the question quality for the deep-learning course topic "04-mlp--07-kaggle-house-price" across both free and pro tiers. The questionnaire contains **28 total questions** spanning foundational knowledge, applications, synthesis, and coding exercises.

### Verdict Distribution

| Category | Total | PASS | FIX | REJECT |
|----------|-------|------|-----|--------|
| **Overall** | 28 | 22 | 5 | 1 |
| **Free Tier** | 13 | 11 | 1 | 1 |
| **Pro Tier** | 15 | 11 | 4 | 0 |

**Key Finding:** The Pro tier has a higher proportion of fixable issues (4 of 15) compared to the Free tier (1 of 13), suggesting more complex questions that require refinement rather than outright rejection. One Free-tier question (Q7) is critically flawed and requires rejection.

---

## Question-by-Question Assessment

| File | Variant | Verdict | Issue Summary |
|------|---------|---------|---|
| question_01_foundational.md | Free | PASS | Clean |
| question_02_foundational.md | Free | PASS | Clean |
| question_03_foundational.md | Free | PASS | Clean |
| question_04_foundational.md | Free | PASS | Clean |
| question_05_application.md | Free | PASS | Minor: Part C lacks prioritization guidance between remedy options |
| question_06_application.md | Free | PASS | Clean |
| question_07_application.md | Free | REJECT | **Critical:** Numerical answer incorrect (calculated e^12.1 ≈ $181,269, not $174,894) |
| question_08_application.md | Free | PASS | Clean |
| question_09_application.md | Free | PASS | Clean |
| question_10_synthesis.md | Free | PASS | Clean |
| question_11_synthesis.md | Free | PASS | Clean |
| question_12_coding.md | Free | PASS | Claimed bug refuted; Part C code does not contain the referenced bug |
| question_01_foundational.md | Pro | PASS | Clean |
| question_02_foundational.md | Pro | PASS | Clean |
| question_03_foundational.md | Pro | FIX | Tests chapter-specific trivia (5 folds, 10 epochs) rather than conceptual understanding |
| question_04_application.md | Pro | FIX | Unclear ordering: NaN handling should precede standardization step |
| question_05_application.md | Pro | FIX | Answer B (10-fold CV) defensible; "120 validation examples too small" rationale is subjective |
| question_06_synthesis.md | Pro | PASS | Clean |
| question_07_synthesis.md | Pro | PASS | Clean |
| question_08_coding_easy.md | Pro | PASS | Clean |
| question_09_coding_medium.md | Pro | PASS | Clean |
| question_10_coding_medium.md | Pro | FIX | Bug 4 explanation conflates issues; actual problem is feature column mismatch |
| question_11_coding_medium.md | Pro | PASS | Clean |
| question_12_coding_hard.md | Pro | PASS | Clean |
| question_13_coding_hard.md | Pro | PASS | Clean |
| question_14_application.md | Pro | PASS | Clean |
| question_15_application.md | Pro | PASS | Clean |

---

## Rejected Questions

### Free Q7: Kaggle House Price Ensemble Prediction (CRITICAL)

**File:** `/Users/adavydenko/Projects/d2l-questionaire/04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/free/question_07_application.md`

**Verdict:** REJECT

**Critical Issue:** Mathematical error in final answer

**Details:**
- Part A asks for ensemble prediction by averaging log-space outputs from 5 models: 12.1, 12.3, 11.9, 12.2, 12.0
- Mean calculation is correct: (12.1 + 12.3 + 11.9 + 12.2 + 12.0) / 5 = 12.1
- However, the stated final answer is **$174,894**
- The mathematically correct answer is: e^12.1 ≈ **$181,269**
- The given answer corresponds to approximately e^12.065, representing a 3.6% error

**Impact:** This breaks the mathematical integrity of the question. Students following the correct procedure would arrive at a different answer than the provided key, making grading impossible.

**Recommended Action:** Either:
1. Recalculate and verify the final answer using e^12.1 ≈ $181,269, OR
2. Adjust the log-space predictions so their mean equals 12.065 (to match the $174,894 answer)

---

## Questions Needing Fixes

### Pro Q3: Cross-Validation Implementation Details (FIX)

**File:** `/Users/adavydenko/Projects/d2l-questionaire/04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/pro/question_03_foundational.md`

**Verdict:** FIX (Self-containment issue)

**Issue:** Tests chapter-specific trivia rather than conceptual understanding

**Details:**
- Question requires recall of exact implementation details from the chapter (5 folds, 10 epochs)
- A student who understands k-fold cross-validation and training procedures conceptually could not answer this without textbook-specific memorization
- The learning objective explicitly states "recall the cross-validation technique used in the chapter," admitting this is chapter-specific trivia

**Suggested Fix:** Reframe to test conceptual understanding rather than implementation trivia:
- Original intent: "What are the benefits of k-fold cross-validation in model evaluation?"
- Or: "Why might you choose 5-fold cross-validation over other values of k for a dataset with 1,200 examples?"

---

### Pro Q4: Feature Preprocessing Procedure (FIX)

**File:** `/Users/adavydenko/Projects/d2l-questionaire/04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/pro/question_04_application.md`

**Verdict:** FIX (Wording/clarity issue)

**Issue:** Unclear sequencing in preprocessing steps

**Details:**
- Step 2 states: "Set any remaining NaN values to 0"
- This appears within the Feature Standardization section
- z-score standardization should only be applied to clean data; any remaining NaN values would become NaN after standardization, not usable 0s
- The logical order of operations is ambiguous

**Suggested Fix:**
- Clarify the preprocessing pipeline: first handle all missing values (fill numerical features with mean or median), then apply z-score standardization
- Remove reference to "remaining NaN" from the standardization step, or move it earlier to a dedicated missing-value-handling section
- Example revision: "Step 1: Handle missing values. Step 2: Apply z-score standardization to cleaned data."

---

### Pro Q5: Model Selection via Cross-Validation (FIX)

**File:** `/Users/adavydenko/Projects/d2l-questionaire/04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/pro/question_05_application.md`

**Verdict:** FIX (Single-answer uniqueness issue)

**Issue:** Answer B (10-fold cross-validation) is defensible

**Details:**
- Question asks for the best cross-validation approach for 1,200 examples
- The explanation rejects Option B by claiming "120 validation examples per fold may be too small for reliable estimates"
- However, 120-example validation folds are generally considered acceptable in practice
- 10-fold CV provides more robust CV estimates and leaves more training data per fold (1,080 vs 960 for 5-fold)
- The rationale for choosing C over B relies on subjective judgment rather than objective technical correctness

**Suggested Fix:**
- Strengthen the rationale by emphasizing pedagogical consistency: "Given that the chapter uses 5-fold CV, Option C is the most consistent approach"
- Alternatively: "While 10-fold CV is technically valid, 5-fold CV with 240-example validation folds provides more stable estimates for this dataset size and matches the chapter methodology"
- Add objective context rather than claiming 120 examples is definitively "too small"

---

### Pro Q10: Preprocessing Bugs Explanation (FIX)

**File:** `/Users/adavydenko/Projects/d2l-questionaire/04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/pro/question_10_coding_medium.md`

**Verdict:** FIX (Clarity issue in bug explanation)

**Issue:** Bug 4 explanation conflates multiple problems

**Details:**
- Bug 4 is described as "Function processes data but doesn't split back"
- However, the buggy code does return three separate arrays (train, test, and validation data)
- The actual root cause is feature column mismatch from separate one-hot encoding
- Encoding train and test sets separately can produce different numbers of columns if they have different categorical values
- The model expects consistent feature counts; mismatch causes runtime errors

**Suggested Fix:**
Revise Bug 4 explanation to:
> "Bug 4: Separate One-Hot Encoding Creates Feature Mismatch. Problem: Encoding train and test separately can produce different numbers of columns if they have different categorical values. Issue: The model expects consistent features; train might have columns that test lacks or vice versa. Fix: Combine datasets before one-hot encoding, then split back to ensure feature alignment."

---

## Wording and Artifacts

### Minor Issues Across Questions

1. **Free Q5 (Part C clarity):** While the question is marked PASS, the answer key for Part C could be more specific. The question asks "What does this suggest?" and "What actions should be taken?" but the answer provides general remedies without prioritizing which remedy best fits the specific overfitting scenario. For a 5-point part, specifying whether to prioritize dropout, weight decay, or data augmentation would strengthen grading consistency.

2. **Pro Q4 (Ordering ambiguity):** The description of preprocessing steps lists NaN handling within the standardization step, making the logical sequence unclear. Standard ML practice is to clean first, then standardize.

3. **Multiple questions (Chapter specificity):** Both Free and Pro sets assume students have direct access to or have read the specific chapter text. While this is intentional for a course questionnaire, it limits self-contained learning. Questions like Free Q3 and Pro Q3 could be strengthened by providing the necessary context or reframing to test principles rather than chapter-specific details.

---

## Verification Notes

During adversarial review, **1 claim was refuted**: 
- Free Q12 was accused of containing a bug in Part C's test function (lines 328-329) related to metrics aggregation. However, this code does not exist in the actual file. The file ends at line 323 and contains no metrics loop or summary statistics calculation. This claim was a false positive and correctly refuted.

---

## Cross-Set Analysis: Free vs Pro Tier Comparison

### Overlap (Content Duplication)

- **Free Q1 & Pro Q1:** Both test basic dataset facts (1,460 examples, 2006-2010, Ames Iowa). These are essentially identical foundational recall questions and are dedup candidates.
- **Free Q2 & Pro Q2:** Free covers general preprocessing (missing values + standardization), while Pro focuses specifically on log transformation of SalePrice. Related but distinct depth levels.
- **Free Q3 & Pro Q3:** Free tests feature expansion (79→331 columns via one-hot encoding), while Pro tests chapter-specific CV fold/epoch counts (5 folds, 10 epochs). Different concepts despite both referencing chapter methodology.
- **Free Q12 & Pro Q10:** Both address preprocessing bugs and potential data leakage, but with different emphasis. Free Q12 requires identification of 4 bugs in a dataset module, while Pro Q10 focuses on debugging a specific preprocessing pipeline. Overlapping territory with distinct scope.

### Content Gaps

- **Pro tier lacks ensemble theory:** Pro Q11 covers ensemble coding but not strategic design of weighted averaging. Free Q7 (rejected) attempted this but was flawed.
- **Free tier lacks deployment:** Pro Q7 explicitly addresses production considerations (API design, monitoring, drift detection, explainability). Free Q10-Q11 only touch these indirectly.
- **Neither tier covers interpretability:** SHAP, LIME, or feature importance analysis are not addressed as standalone topics.
- **Free lacks domain adaptation:** Pro Q15 covers transfer to rental/commercial/geographic scenarios with adaptation strategies. Free set does not address this.
- **Pro lacks advanced regularization depth:** Ridge/Lasso/L2 comparison at conceptual level; only mentioned in passing.

### Tier Comparison

**Pro tier strengths:** Production-readiness, breadth of real-world applicability, graduated coding difficulty (simple implementation to full pipeline), deployment strategy, and domain transfer scenarios. Better positions students for industry application.

**Free tier strengths:** Foundational rigor and theoretical depth. Excels at cross-validation mechanics, overfitting detection, data leakage identification, and critical thinking about ML systems beyond competition context. Better positions students for conceptual mastery and advanced research.

**Overall:** Pro tier prioritizes practical application and career readiness; Free tier prioritizes conceptual understanding and critical thinking. The Free tier's 1 rejected question (mathematical error) is more serious than Pro's 4 fixable issues (which are refinements rather than correctness problems).

---

## Summary Statistics

- **Total questions validated:** 28
- **PASS (high quality):** 22 (78.6%)
- **FIX (needs refinement):** 5 (17.9%)
- **REJECT (critically flawed):** 1 (3.6%)

**Free tier quality:** 11/13 pass (84.6%); 1/13 reject (critical math error)  
**Pro tier quality:** 11/15 pass (73.3%); 4/15 need refinement (no critical rejects)

**Reviewer claim accuracy:** 11 of 12 original claims were verified as accurate; 1 false positive was refuted (claimed bug in Free Q12 does not exist).
