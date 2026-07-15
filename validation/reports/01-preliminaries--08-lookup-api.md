# Validation Report: 01-preliminaries--08-lookup-api

## Summary

This report validates 28 questions (12 free-tier, 16 pro-tier) for the Lookup API chapter of the Deep Learning course. The validation employed adversarial verification to distinguish genuine defects from refuted claims.

| Verdict | Total | Free | Pro |
|---------|-------|------|-----|
| PASS | 18 | 8 | 10 |
| FIX | 7 | 3 | 4 |
| REJECT | 3 | 1 | 2 |

---

## Per-Question Assessment

| File | Variant | Verdict | Issue Summary |
|------|---------|---------|----------------|
| question_01_foundational.md | Free | PASS | Clean |
| question_02_foundational.md | Free | PASS | Clean |
| question_03_foundational.md | Free | PASS | Clean |
| question_04_foundational.md | Free | FIX | Tests chapter trivia rather than API exploration skills; reframe to test practical discovery techniques |
| question_05_application.md | Free | PASS | Clean |
| question_06_application.md | Free | REJECT | Critical: NumPy default is float64, not float32; NumPy code mislabeled as MXNet |
| question_07_application.md | Free | PASS | Minor wording: "Using size parameter (not standard)" awkwardly phrased |
| question_08_application.md | Free | FIX | Framework confusion: NumPy labeled as MXNet; code examples and answer misidentify framework |
| question_09_synthesis.md | Free | PASS | Clean |
| question_10_synthesis.md | Free | FIX | Invalid Python syntax: help() returns None, not signature; pseudocode comments needed |
| question_11_coding.md | Free | PASS | Clean |
| question_12_coding.md | Free | PASS | Version-dependent: PyTorch ReLU count specification may vary across versions |
| question_01_foundational.md | Pro | PASS | Minor wording: "all callable functions and classes" imprecise; dir() returns all attributes |
| question_02_foundational.md | Pro | PASS | Clean |
| question_03_foundational.md | Pro | PASS | Minor wording: Jupyter pager display description imprecise |
| question_04_foundational.md | Pro | FIX | Invalid syntax: cannot assign to tensor literals (e.g., `tensor([...]) = torch.ones(4)`) |
| question_05_foundational.md | Pro | PASS | Clean |
| question_06_application.md | Pro | FIX | Chapter reference "Chapter 2.7 Documentation" does not align with d2l.ai structure |
| question_07_application.md | Pro | FIX | Chapter reference "Chapter 2.7 Documentation" does not align with d2l.ai structure |
| question_08_application.md | Pro | FIX | Chapter reference "Chapter 2.7 Documentation" does not align with d2l.ai structure |
| question_09_application.md | Pro | REJECT | Critical: torch.ones() with requires_grad=True on int32 fails; PyTorch requires float/complex for gradients |
| question_10_application.md | Pro | PASS | Clean |
| question_11_application.md | Pro | PASS | Clean |
| question_12_synthesis.md | Pro | PASS | Clean |
| question_13_synthesis.md | Pro | PASS | Clean |
| question_14_synthesis.md | Pro | PASS | Clean |
| question_15_coding.md | Pro | REJECT | Critical: torch.random.uniform() does not exist; sample solution teaches incorrect API |
| question_16_coding.md | Pro | PASS | Clean |

---

## Rejected Questions

### Free Question 6: Framework Consistency (REJECT)

**Critical Issues:**

1. **Answer Correctness (Critical)**: Line 17 states `np.ones(3)` returns float32, but NumPy defaults to float64. This contradicts the correct answer section (line 30) which acknowledges "NumPy's float64 default." The question contains a factual error.

2. **Code Validity (Major)**: Line 17 shows `np.ones(3)` labeled as "MXNet," but `np` is the NumPy alias. MXNet uses `mxnet.ndarray.ones()` or `mx.nd.ones()`, not NumPy syntax. The question confuses NumPy with MXNet.

3. **Self-Containment (Major)**: The question vaguely references "the material's examples" without verification. The premise is undermined by NumPy/MXNet confusion and the false float32 claim contradicting documented NumPy behavior.

**Suggested Fix**: Remove this question or completely rewrite it. Verify all framework defaults against official documentation (NumPy: float64; PyTorch: float32; TensorFlow: float32). Correct all framework code labels.

---

### Pro Question 9: torch.ones() with Requirements (REJECT)

**Critical Issues:**

1. **Answer Correctness (Critical)**: The final function call in part (c) fails: `torch.ones(3, 4, dtype=torch.int32, device=device, requires_grad=True)`. PyTorch raises `RuntimeError: 'Only Tensors of floating point and complex dtype can require gradients'`. Integer tensors cannot track gradients. The sample solution is invalid.

2. **Metadata (Minor)**: Reference to "Chapter 2.7 Documentation" does not align with d2l.ai book structure.

**Suggested Fix**: Either (1) remove `requires_grad=True` from part (a) requirements, (2) change `dtype=torch.int32` to `dtype=torch.float32`, or (3) explicitly explain why both requirements cannot be met simultaneously and have students choose. Example correction: "Note: requires_grad=True only works with floating-point tensors. If you need int32, you must use a float dtype or forgo gradient tracking."

---

### Pro Question 15: Coding Exercise - Random Function Discovery (REJECT)

**Critical Issues:**

1. **Code Validity (Critical)**: Line 130 calls `torch.random.uniform(0.0, 1.0, (2, 3))`, but this function does not exist. `torch.random` contains only Generator and seeding functions, not a `uniform()` method. Testing confirms `AttributeError`. The correct function is `torch.rand()`.

2. **Answer Correctness (Critical)**: As a coding exercise specifically about API exploration (using `dir()`, `help()` to discover functions), the sample solution demonstrates incorrect PyTorch API. This defeats the pedagogical purpose and teaches students wrong API usage. The discovery path leads to `torch.rand()`, not `torch.random.uniform()`.

**Suggested Fix**: Replace `torch.random.uniform(0.0, 1.0, (2, 3))` with `torch.rand(2, 3)`. Update comments to show API exploration: `dir(torch)` reveals `rand` is available; `dir(torch.random)` shows only Generator management, not uniform generation.

---

## Questions Needing Fixes

### Free Question 4: Frameworks in Chapter (FIX)

**Major Issue - Self-Containment**: The question tests recall of what frameworks the chapter demonstrates (trivia about the text) rather than understanding the lookup API concept itself. Students can answer correctly by memorizing framework names without understanding how to use `dir()` and `help()` to explore APIs.

**Suggested Fix**: Reframe to test API exploration skills: "Using the lookup techniques you learned (dir() and help()), how would you discover all available optimizers in any deep learning framework's module? What would you do first, and then what?" Or test understanding of cross-framework API consistency rather than chapter trivia.

---

### Free Question 8: API Comparison Across Frameworks (FIX)

**Major Issues**:

1. **Self-Containment**: Line 12 lists `dir(np.random) (MXNet)` but `np` is NumPy, not MXNet. This replicates the framework confusion from Q6.

2. **Code Validity**: The code examples (lines 11-14) do not correctly represent all four frameworks. Using `np.random` for MXNet is incorrect—MXNet's random module is `mxnet.random` or `mxnet.ndarray.random`.

3. **Answer Correctness**: Lines 37-41 describe `MXNet (np.random)` with characteristics that actually match NumPy (function-based approach, ~20 functions), not MXNet. The comparison is invalid due to misidentified framework.

**Suggested Fix**: Correct all framework code labels. Use actual MXNet API: `mxnet.random.uniform()` or `mxnet.ndarray.random.uniform()`. Verify each framework's module contents with current documentation before finalizing the comparison table.

---

### Free Question 10: API Exploration Workflow (FIX)

**Issues**:

1. **Code Validity (Minor)**: Line 40: `signature = help(function)` is invalid Python. `help()` prints to stdout and returns `None`. This should be labeled pseudocode or replaced with `inspect.signature()` for actual implementation.

2. **Clarity (Minor)**: Line 36 comment "Filter relevant modules (nn, random, linalg, etc.)" is vague about which frameworks have which modules. Clarify with: "Filter relevant modules (e.g., nn for PyTorch, random for all, linalg for some)" to show awareness that module availability varies.

**Suggested Fix**: Label Line 40 as pseudocode with comment: `# Step 2: Function signature analysis using help() for inspection`. Expand line 36 comment to specify which frameworks expose which standard modules.

---

### Pro Question 4: torch.ones() Examples (FIX)

**Major Issue - Code Validity**: Lines 26 and 29 contain invalid Python syntax. The examples attempt to assign to tensor literals:
```
tensor([1., 1., 1., 1.]) = torch.ones(4)
tensor([[1., 1., 1.], [1., 1., 1.]]) = torch.ones(2, 3)
```
Python cannot assign to literal expressions. This raises `SyntaxError` and confuses students learning PyTorch.

**Suggested Fix**: Use valid syntax with proper comments:
```python
# Creates a 1D tensor with 4 ones
torch.ones(4)  # tensor([1., 1., 1., 1.])

# Creates a 2x3 tensor filled with ones
torch.ones(2, 3)  # tensor([[1., 1., 1.], [1., 1., 1.]])
```
Or use proper assignment:
```python
x = torch.ones(4)  # tensor([1., 1., 1., 1.])
y = torch.ones(2, 3)  # tensor([[1., 1., 1.], [1., 1., 1.]])
```

---

### Pro Questions 6, 7, 8: Chapter References (FIX)

**Issues (All Three)**:

**Metadata (Minor)**: References to "Chapter 2.7 Documentation" do not align with d2l.ai book structure. The d2l book does not have a standard "Chapter 2.7" for documentation/API exploration.

**Suggested Fix**: Update all three questions to reference the actual chapter/section in d2l.ai that covers API exploration techniques. Replace with generic reference like "Chapter on Documentation and API Exploration" or "Lookup API Chapter" if specific mapping is unavailable.

**Files Affected**:
- `/Users/adavydenko/Projects/d2l-questionaire/01-chapter_preliminaries/08 - lookup-api/questions/pro/question_06_application.md`
- `/Users/adavydenko/Projects/d2l-questionaire/01-chapter_preliminaries/08 - lookup-api/questions/pro/question_07_application.md`
- `/Users/adavydenko/Projects/d2l-questionaire/01-chapter_preliminaries/08 - lookup-api/questions/pro/question_08_application.md`

---

## Wording and Artifacts

**Recurring Minor Issues**:

1. **Imprecise Function Descriptions** (3 instances: Free Q1 pro variant, Pro Q1, Pro Q3): The phrase "list all callable functions and classes" is technically imprecise. `dir()` returns all attributes, including non-callable variables. Recommendation: Use "list all attributes, functions, and classes within a module" or "explore the public interface."

2. **Jupyter Display Descriptions** (Pro Q3): Statement that `?` displays "in a new browser window/pane" is imprecise. The pager depends on Jupyter setup and may appear in-cell or in a separate pane. Recommendation: Use "in Jupyter's help pane or output area."

3. **Version-Dependent Expectations** (Free Q12): Expected output specifies exactly 6 ReLU-related functions, but this count depends on PyTorch version. Different versions may have additional activation functions or naming variations. Recommendation: Add PyTorch version specification or phrase output as "example: relu, relu6, leaky_relu, prelu, rrelu, elu" with note that counts may vary.

---

## Cross-Set Analysis (Free vs Pro)

### OVERLAP

1. **Free Q1 & Pro Q1**: Both ask which function lists module contents (`dir()`) - essentially identical foundational recall questions
2. **Free Q2 & Pro Q2**: Both test understanding of Python naming conventions (ignoring `__` prefixed functions) - identical True/False questions
3. **Free Q3 & Pro Q3**: Free asks fill-in-the-blank for `help(torch.ones)` syntax; Pro Q3 covers Jupyter `?` and `??` shortcuts - similar foundational topic but different formats
4. **Free Q4 & Pro Q4**: Free asks about frameworks mentioned in material; Pro Q4 asks specifically about `torch.ones()` function - both basic multiple choice but on different subtopics
5. **Free Q5 & Pro Q6**: Both are medium-difficulty application scenarios involving PyTorch optimizers and framework migration respectively - similar exploration workflow but different domains
6. **Free Q6 & Pro Q10**: Both analyze default float32 across frameworks and cross-framework tensor creation comparison - same conceptual focus on consistency
7. **Free Q7 & Pro Q11**: Both debugging scenarios with incorrect PyTorch parameters requiring `help()` exploration - nearly identical problem structures
8. **Free Q8 & Pro Q8**: Both scenario-based medium difficulty comparing API exploration across frameworks - similar analytical goals

### GAPS

**Pro Set Gaps:**
- Lacks synthesis on "source code exploration as learning strategy" (Free Q9 covers this extensively)
- Missing practical coding exercise focusing on module exploration automation (Free Q11's structured module analysis)
- No error-resolution coding exercise with real buggy code to debug (Free Q12)

**Free Set Gaps:**
- No coverage of Jupyter notebook-specific shortcuts (`?` and `??`)
- Missing practical framework migration walkthrough (Pro Q6 directly addresses this)
- No strategic evaluation of API exploration methods for different goals (Pro Q8 compares efficiency)
- Missing advanced synthesis on team learning strategies and implementation protocols (Pro Q12)
- No innovation challenge for future technologies (Pro Q14)

### COMPARISON

The Pro set is stronger overall. It provides better scaffolding for practical application with medium-difficulty scenarios targeting specific use cases (migration, debugging, strategy selection) before advancing to hard synthesis questions. The Pro set also includes explicit Jupyter integration and team-level considerations absent from Free. However, Free Q9 offers unique value with deeper pedagogical analysis of source code exploration that Pro lacks, making Free superior for understanding *why* exploration matters beyond technique. A merged curriculum would combine Free's conceptual depth with Pro's practical progressions.

---

## Verification Summary

During adversarial verification, **1 claim was refuted**: Pro Q8's suggestion that the question violated a constraint about "using only API exploration techniques from the chapter (no external searches)." This constraint does not exist in the question file; Goal C's recommendation to combine help() with external documentation does not contradict any stated constraint.

All other findings were confirmed through code execution, framework API documentation review, and Python syntax validation.

---

## Remediation Priority

1. **Critical (Block deployment)**: Pro Q9, Pro Q15, Free Q6 - contain invalid code or contradicting answers
2. **High (Fix before publication)**: Free Q4, Free Q8, Pro Q4 - framework confusion or pedagogical misalignment
3. **Medium (Fix in next review cycle)**: Free Q10, Pro Q6/Q7/Q8 - documentation/syntax clarity issues
4. **Low (Consider for next edition)**: Wording improvements and version-dependent specifications
