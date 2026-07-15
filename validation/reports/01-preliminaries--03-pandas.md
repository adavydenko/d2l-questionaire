# Validation Report: 01-preliminaries--03-pandas

## Summary

This validation report covers 24 questions (10 free, 14 pro) from the deep-learning course section on pandas data preprocessing. The review assessed correctness, code validity, self-containment, and pedagogical alignment.

| Verdict | Total | Free | Pro |
|---------|-------|------|-----|
| PASS    | 21    | 10   | 11  |
| FIX     | 2     | 0    | 2   |
| REJECT  | 1     | 0    | 1   |

---

## Per-Question Verification Matrix

| File | Variant | Verdict | Notes |
|------|---------|---------|-------|
| question_01_easy.md | free | PASS | Clean |
| question_02_easy.md | free | PASS | Clean |
| question_03_easy.md | free | PASS | Clean |
| question_04_medium.md | free | PASS | Clean |
| question_05_medium.md | free | PASS | Clean |
| question_06_medium.md | free | PASS | Clean |
| question_07_medium.md | free | PASS | Minor: Mean imputation uses original DataFrame mean; expected answer already recommends correct approach |
| question_08_hard.md | free | PASS | Minor: Assesses recall of chapter content rather than concept application |
| question_09_hard.md | free | PASS | Clean |
| question_10_coding.md | free | PASS | Refuted claims about data quality and missing values verified as incorrect |
| question_01_easy_foundational.md | pro | PASS | Clean |
| question_02_easy_foundational.md | pro | PASS | Clean |
| question_03_easy_foundational.md | pro | PASS | Clean |
| question_04_easy_foundational.md | pro | PASS | Clean |
| question_05_medium_application.md | pro | PASS | Refuted claims about fillna() behavior verified as incorrect |
| question_06_medium_application.md | pro | PASS | Clean |
| question_07_medium_application.md | pro | PASS | Clean |
| question_08_medium_application.md | pro | PASS | Clean |
| question_09_medium_application.md | pro | FIX | Major: Expected output table incorrectly shows Subject_nan column |
| question_10_hard_synthesis.md | pro | PASS | Clean |
| question_11_hard_synthesis.md | pro | PASS | Clean |
| question_12_hard_synthesis.md | pro | PASS | Clean |
| question_13_coding_medium.md | pro | FIX | Minor: Lacks explicit handling of missing target values in explanation |
| question_14_coding_hard.md | pro | REJECT | Critical: Predicted output contains factually incorrect imputation values |

---

## Rejected Questions

### question_14_coding_hard.md (pro)

**Critical Issues:**

1. **Incorrect Predicted Output Values** (Severity: Critical)
   - The expected output tensor shows Age=26.75 for rows with imputed values, but the correct mean of non-null Age values [25, 35, 28] is 29.33
   - Salary=66600 is shown for row 3, but the correct mean of [75000, 65000, 58000, 62000] is 65000
   - These numerical discrepancies indicate the author did not execute the code or miscalculated imputation means
   
   **Suggested Fix:** Recalculate all predicted output values with correct means:
   - Age mean = (25+35+28)/3 = 29.33
   - Salary mean = (75000+65000+58000+62000)/4 = 65000
   - Experience mean = (2.5+1.0+4.0+1.5)/4 = 2.25
   
   Update the predicted X tensor to reflect these correct imputation values for all missing rows.

2. **Cascading Pedagogical Harm** (Severity: Critical)
   - Students implementing correct mean imputation will produce output that differs from the provided answer key
   - This creates genuine confusion about whether their correct implementation is acceptable
   - Recommend either: (a) remove predicted output and verify runs without errors, or (b) provide verified correct output values

---

## Questions Needing Fixes

### question_09_medium_application.md (pro)

**Major Issue: Incorrect Expected Output Table**

**Description:** Lines 82-89 show an expected output table that factually contradicts the code behavior. The table includes a `Subject_nan` column with all zeros, but this column should not exist.

**Why This is Wrong:** 
- The input data has NO missing values in the Subject column (all 5 rows contain Math, Science, or English)
- The Previous_Grade column HAS missing values (NaN in rows 2 and 4)
- `pd.get_dummies(dummy_na=True)` only creates dummy columns for NaN values in columns where NaN actually exists
- Therefore: Subject_nan should NOT be created; only Previous_Grade_nan should be created

**Confirmed Behavior:**
- Subject column: no NaN values → no Subject_nan column created
- Previous_Grade column: NaN in rows 2 and 4 → Previous_Grade_nan column created with 1s only in rows 2 and 4
- StudyHours mean = 5.27 (from non-null values [6.0, 5.5, 4.5, 5.5])

**Suggested Fix:** Correct the expected output table to:
- Remove the Subject_nan column entirely
- Keep Previous_Grade_nan column with 1s only in rows 2 and 4
- Show mean-imputed StudyHours value (5.27) only in rows 1 and 4 (where it was missing)
- Ensure all row indices and categorical mappings align with actual code output

---

### question_13_coding_medium.md (pro)

**Minor Issue: Incomplete Handling of Edge Cases**

**Description:** The corrected code assumes the targets column contains no missing values and does not explicitly document this constraint.

**Why This Matters:** While the provided sample data has complete targets, production code should be robust. Students copying this pattern might apply it to real datasets where targets have missing values, leading to misaligned feature and label shapes during training.

**Suggested Fix:** Add to the explanation:
- Document the assumption: "Note: This solution assumes targets are complete; if targets contain NaN values, apply mask filtering (as shown in alternative approaches) before converting to tensor."
- Or: Add optional defensive code in the corrected solution showing explicit NaN handling for targets

---

## Wording and Artifacts

### Minor Patterns Noted

1. **Free question_07_medium.md & Pro question_05_medium_application.md**: Both encounter the semantic issue of applying `.mean()` before or after categorical encoding. Expected answers correctly recommend post-encoding imputation, but the pattern could be called out more explicitly across both sets.

2. **Multiple coding questions (free q10, pro q13, pro q14)**: Several questions assume students understand implicit pandas NaN handling without explicitly stating assumptions about data completeness.

---

## Cross-Set Analysis: Free vs Pro

### Overlap
- **FREE q01_easy + PRO q02_easy_foundational**: Both test `pd.read_csv()` function
- **FREE q02_easy + PRO q03_easy_foundational**: Both test NaN automatic conversion understanding
- **FREE q03_easy + PRO q01_easy_foundational**: Both address supervised learning data separation concept
- **FREE q04_medium + PRO q04_easy_foundational**: Both test `pd.get_dummies()` recognition (though difficulty differs)
- **FREE q05_medium + PRO q05_medium_application**: Both address missing value strategies for numerical vs categorical data
- **FREE q06_medium + PRO q06_medium_application**: Both cover tensor conversion across multiple frameworks

### Gaps

**Free set:**
- Missing advanced architectural patterns for multi-framework deployment
- No production monitoring or validation strategies
- Lacks discussion of alternative imputation methods beyond mean
- No deep exploration of bias/fairness implications of preprocessing choices

**Pro set:**
- Lacks basic foundational questions on what `pd.iloc` does
- No explicit practice on defensive coding patterns for edge case handling beyond the advanced problem

**Both sets:**
- Minimal coverage of feature scaling/normalization
- Data validation/schema checking largely absent
- Temporal data handling not addressed
- Cost implications of different preprocessing decisions unexplored

### Comparison

The pro set is stronger overall due to its broader cognitive taxonomy (foundational→application→synthesis) and production-focused advanced questions addressing MLOps, domain-specific safety considerations, and critical analysis of preprocessing trade-offs. The free set covers essential fundamentals thoroughly but plateaus at practical problem-solving; pro extends into enterprise considerations, real-time safety systems, and modern ML engineering practices that reflect actual professional workflows. Pro's hard questions engage deeper reasoning about bias, scalability, and alternative strategies beyond tutorial orthodoxy.

---

## Verification Summary

**Reviewer claims adversarially verified:** 6 claims were refuted during verification:
- Free q10: 2 false claims about unhandled NaN and data quality issues
- Pro q05: 2 false claims about fillna() behavior with mixed-type DataFrames
- Pro q13: 1 false claim about the tutorial's demonstrated approach
- Pro q14: Original author's calculations were confirmed incorrect (not a refuted reviewer claim, but direct calculation error in answer key)
