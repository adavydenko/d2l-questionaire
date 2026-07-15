# Validation Report — d2l-questionaire

**Scope:** 838 draft questions across 31 topics in 5 chapters, free and pro variants. (16 of these, in `01 - index/pro/questions/`, sit outside the standard folder layout and were caught and validated in a follow-up run — see the note under Structural findings.)
**Method:** mechanical lint (scripted) → Haiku validator agents (8-criteria rubric, batches of 5) → independent adversarial verifiers on every critical/major finding (unconfirmed claims dropped) → per-topic cross-set analysis → this consolidated report. Ground truth: model knowledge (no d2l.ai fetching); code traced by reading, not executed. Question files were not modified.

## Executive summary

| Verdict | Count | Share | Meaning |
|---|---|---|---|
| PASS | 612 | 74% | production-ready as is |
| FIX | 158 | 19% | usable after listed edits |
| REJECT | 52 | 6% | confirmed critical defect (wrong answer key, broken code/logic, unanswerable) |

Key takeaways:

1. **Chapters 2–4 are close to production-ready** (85–88% PASS; only 14 rejects across 14 topics).
2. **Chapter 5 (Builder's Guide) is the weakest set** — 51% PASS. Its 72-question pro bundle in `00-all/` alone accounts for 11 rejects and 41 fix-needed questions, and `02-parameters` has 5 rejects out of 12 questions.
3. **Chapter 1 (Preliminaries) needs a cleanup pass** — 17 rejects, concentrated in coding questions whose *answer keys contain wrong predicted outputs* (e.g. wrong imputed means in pandas q14, wrong matrix-vector products in linear-algebra q07/q17) or invalid framework code (TensorFlow item assignment, deprecated `torch.symeig`).
4. **Free vs pro overall:** free 80% PASS / 7% REJECT; pro 69% PASS / 6% REJECT. Pro sets are consistently judged deeper and better-structured, but carry systematic 'MiniMax Agent' footers and more wrong-code-output defects. Free sets are cleaner but shallower and duplicate pro content heavily.
5. **Redundancy is high:** 306 near-duplicate pairs detected (free questions mirroring pro questions nearly verbatim, plus literal `* - 2.md` file copies in `02-linreg/06-generalization`). Production set should be deduplicated using the per-topic OVERLAP lists.

### Results by chapter

| Chapter | Questions | PASS | FIX | REJECT | PASS % |
|---|---|---|---|---|---|
| Ch 1 Preliminaries | 212 | 144 | 51 | 17 | 67% |
| Ch 2 Linear Regression | 151 | 132 | 15 | 4 | 87% |
| Ch 3 Linear Classification | 129 | 109 | 17 | 3 | 84% |
| Ch 4 Multilayer Perceptrons | 199 | 164 | 28 | 7 | 82% |
| Ch 5 Builder's Guide | 147 | 75 | 51 | 21 | 51% |
| **Total** | **838** | **624** | **162** | **52** | **74%** |

### Results by topic

| Topic | Total | PASS | FIX | REJECT | Report |
|---|---|---|---|---|---|
| 01-preliminaries--01-index (follow-up run) | 16 | 12 | 4 | 0 | [report](reports/01-preliminaries--01-index.md) |
| 01-preliminaries--02-ndarray | 29 | 19 | 9 | 1 | [report](reports/01-preliminaries--02-ndarray.md) |
| 01-preliminaries--03-pandas | 24 | 21 | 2 | 1 | [report](reports/01-preliminaries--03-pandas.md) |
| 01-preliminaries--04-linear-algebra | 29 | 18 | 8 | 3 | [report](reports/01-preliminaries--04-linear-algebra.md) |
| 01-preliminaries--05-calculus | 27 | 21 | 3 | 3 | [report](reports/01-preliminaries--05-calculus.md) |
| 01-preliminaries--06-autograd | 27 | 9 | 15 | 3 | [report](reports/01-preliminaries--06-autograd.md) |
| 01-preliminaries--07-probability | 32 | 26 | 3 | 3 | [report](reports/01-preliminaries--07-probability.md) |
| 01-preliminaries--08-lookup-api | 28 | 18 | 7 | 3 | [report](reports/01-preliminaries--08-lookup-api.md) |
| 02-linreg--01-linear-regression | 43 | 39 | 4 | 0 | [report](reports/02-linreg--01-linear-regression.md) |
| 02-linreg--05-linear-regression-concise | 25 | 18 | 4 | 3 | [report](reports/02-linreg--05-linear-regression-concise.md) |
| 02-linreg--06-generalization | 49 | 44 | 4 | 1 | [report](reports/02-linreg--06-generalization.md) |
| 02-linreg--07-weight-decay | 34 | 31 | 3 | 0 | [report](reports/02-linreg--07-weight-decay.md) |
| 03-linclass--01-softmax-regression | 30 | 28 | 1 | 1 | [report](reports/03-linclass--01-softmax-regression.md) |
| 03-linclass--05-softmax-regression-concise | 31 | 27 | 4 | 0 | [report](reports/03-linclass--05-softmax-regression-concise.md) |
| 03-linclass--06-generalization-classification | 36 | 33 | 2 | 1 | [report](reports/03-linclass--06-generalization-classification.md) |
| 03-linclass--07-environment-and-distribution-shift | 32 | 21 | 10 | 1 | [report](reports/03-linclass--07-environment-and-distribution-shift.md) |
| 04-mlp--01-mlp | 47 | 40 | 6 | 1 | [report](reports/04-mlp--01-mlp.md) |
| 04-mlp--02-mlp-implementation | 20 | 16 | 2 | 2 | [report](reports/04-mlp--02-mlp-implementation.md) |
| 04-mlp--03-backprop | 36 | 27 | 6 | 3 | [report](reports/04-mlp--03-backprop.md) |
| 04-mlp--04-numerical-stability-and-init | 20 | 17 | 3 | 0 | [report](reports/04-mlp--04-numerical-stability-and-init.md) |
| 04-mlp--05-generalization-deep | 22 | 21 | 1 | 0 | [report](reports/04-mlp--05-generalization-deep.md) |
| 04-mlp--06-dropout | 26 | 21 | 5 | 0 | [report](reports/04-mlp--06-dropout.md) |
| 04-mlp--07-kaggle-house-price | 28 | 22 | 5 | 1 | [report](reports/04-mlp--07-kaggle-house-price.md) |
| 05-builders--00-all | 72 | 20 | 41 | 11 | [report](reports/05-builders--00-all.md) |
| 05-builders--01-model-construction | 11 | 9 | 2 | 0 | [report](reports/05-builders--01-model-construction.md) |
| 05-builders--02-parameters | 12 | 6 | 1 | 5 | [report](reports/05-builders--02-parameters.md) |
| 05-builders--03-init-param | 10 | 9 | 1 | 0 | [report](reports/05-builders--03-init-param.md) |
| 05-builders--04-lazy-init | 10 | 7 | 1 | 2 | [report](reports/05-builders--04-lazy-init.md) |
| 05-builders--05-custom-layer | 10 | 8 | 1 | 1 | [report](reports/05-builders--05-custom-layer.md) |
| 05-builders--06-read-write | 10 | 8 | 0 | 2 | [report](reports/05-builders--06-read-write.md) |
| 05-builders--07-use-gpu | 12 | 8 | 4 | 0 | [report](reports/05-builders--07-use-gpu.md) |

## Structural findings (mechanical lint)

- **306 near-duplicate pairs** (question-stem similarity ≥ 0.72) across 20 topics — full list in `lint.json`. Includes free↔pro near-verbatim copies (e.g. ndarray `question_02_foundational.md` free vs pro at 0.91) and duplicated files (`question_03_foundational - 2.md` etc. in `02-linreg/06-generalization`).
- **400 files with structural flags** (missing explicit answer/explanation headings, missing difficulty labels, LLM artifacts). Many 'missing explanation' flags are heading-style variance rather than absent content — validator verdicts above are authoritative.
- **Stray non-question files inside question folders** (excluded from validation): `question_set_summary.md`, `research_plan_calculus_questions.md`, `ndarray_complete_content.md`, `README.md`.
- **Repo hygiene:** `01-chapter_preliminaries/01 - index/` keeps its 16 pro questions in a non-standard location (`pro/questions/` with no free/pro split) — they were missed by the main sweep for exactly this reason and validated in a follow-up run (12 PASS / 4 FIX / 0 REJECT); `02 - ndarray/promt.md` is empty and misnamed; all Chapter-5 prompts are misnamed `promt.md`; Chapter 5 keeps all pro questions in `00-all/` instead of per-topic folders.
- 'MiniMax Agent - Educational Content Creator' footers appear across pro sets and should be stripped before publishing.

## Rejected questions — all 52

Each entry lists the confirmed critical issue (survived adversarial verification). Details and suggested fixes are in the per-topic reports.

### 01-preliminaries--02-ndarray (1)

- `01-chapter_preliminaries/02 - ndarray/questions/free/question_12_application.md` — Part B TensorFlow code (line 74: X[0, 0].assign(X[0, 0] + 10)) is invalid. TensorFlow does not support direct element-wise assignment on Variables through indexing. Indexing a Variable returns a Tenso

### 01-preliminaries--03-pandas (1)

- `01-chapter_preliminaries/03 - pandas/questions/pro/question_14_coding_hard.md` — The predicted output X tensor contains factually incorrect numerical values. Specifically, the Age column means are wrong: Row 1 shows Age=26.75 but should be 29.33 (mean of [25, 35, 28]). Row 4 shows

### 01-preliminaries--04-linear-algebra (3)

- `01-chapter_preliminaries/04 - linear-algebra/questions/pro/question_07_matrix_vector.md` — The marked correct answer initially states y = [4, 6, 8], but the correct answer is y = [-4, 6, 10]. While a correction is provided below, having the wrong answer in the 'Correct Answer' section is a
- `01-chapter_preliminaries/04 - linear-algebra/questions/pro/question_17_predict_output.md` — Operation 10 predicted output is incorrect. Given A=[[2.0, 1.0], [0.0, 3.0]] and x=[1.0, 2.0], computing A * x.unsqueeze(1) should broadcast x.unsqueeze(1)=[[1.0], [2.0]] to [[1.0, 1.0], [2.0, 2.0]],
- `01-chapter_preliminaries/04 - linear-algebra/questions/pro/question_18_implement_module.md` — Line 264 uses deprecated torch.symeig which was removed in PyTorch 1.13+. Should use torch.linalg.eigh instead: 'eigenvalues = torch.linalg.eigh(torch.mm(self.weight, self.weight.t()))[0]'

### 01-preliminaries--05-calculus (3)

- `01-chapter_preliminaries/05 - calculus/questions/free/question_07_application.md` — Part B marked answer is -0.245, but the detailed explanation calculates 0.000636. The calculation shown does not support the answer key. The note at line 57 acknowledges the discrepancy but leaves it
- `01-chapter_preliminaries/05 - calculus/questions/free/question_11_coding.md` — The expected output is mathematically incorrect. For w=[0.5, -0.3, 0.1], x=[2.0, -1.0], y=0.8: prediction = 1.4, error = 0.6, so gradients should be [1.2, -0.6, 0.6], not [-0.768, 0.384, 0.384]. The a
- `01-chapter_preliminaries/05 - calculus/questions/free/question_12_coding.md` — Line 235 in visualize_results() references `loss_history` which is not in scope. The function receives parameters (model, x_train, y_train, x_test, y_test) but loss_history is defined in train_model()

### 01-preliminaries--06-autograd (3)

- `01-chapter_preliminaries/06 - autograd/questions/free/question_02_foundational.md` — The question tests specific historical dates (1964, 1980, late 1980s) that are unlikely to be emphasized in the d2l.ai autograd chapter. This question depends on the chapter containing a detailed hist
- `01-chapter_preliminaries/06 - autograd/questions/free/question_15_coding_advanced.md` — Part B: The backward() method in QuantizedLinear has incorrect gradient computations. Line 274: 'grad_input = grad_output.mm(weight)' is dimensionally wrong for general batch sizes. The correct formul
- `01-chapter_preliminaries/06 - autograd/questions/pro/question_11_synthesis_framework_integration.md` — Multiple code blocks have syntax errors and undefined references: (1) convert_tensor function (lines 63-82): `converted_tensor` is referenced on line 81 but never assigned in all branches (missing eli

### 01-preliminaries--07-probability (3)

- `01-chapter_preliminaries/07 - probability/questions/free/question_15_coding.md` — Syntax errors in the model solution code prevent it from running. Line 283 has a trailing backslash continuation character before a blank line: 'print(f"  ⚠️  Base rate fallacy: Even with positive tes
- `01-chapter_preliminaries/07 - probability/questions/free/question_16_coding.md` — Lines 434-437 in the example usage section contain corrupted string escaping. The code mixes literal newlines with escaped quotes in the middle of a Python string literal, making it syntactically inva
- `01-chapter_preliminaries/07 - probability/questions/pro/question_06_application.md` — Critical arithmetic error in Part A. The calculation shows P(D=1) = 0.00199700 (which is ~0.002 or 0.2%) but the answer header incorrectly labels this as '0.011485 or 1.1485%'. This is off by a factor

### 01-preliminaries--08-lookup-api (3)

- `01-chapter_preliminaries/08 - lookup-api/questions/free/question_06_application.md` — The explanation states that NumPy (line 17, labeled incorrectly as 'MXNet') has a default of float32, but NumPy actually defaults to float64. This is a fundamental factual error that undermines the en
- `01-chapter_preliminaries/08 - lookup-api/questions/pro/question_09_application.md` — The final function call in part (c) is incorrect: torch.ones(3, 4, dtype=torch.int32, device=device, requires_grad=True) will fail. PyTorch does not allow requires_grad=True for integer tensors; this
- `01-chapter_preliminaries/08 - lookup-api/questions/pro/question_15_coding.md` — In explore_random_functions() at line 130, the code calls torch.random.uniform(0.0, 1.0, (2, 3)), but this function does not exist in PyTorch. PyTorch does not have torch.random.uniform() in its stand

### 02-linreg--05-linear-regression-concise (3)

- `02-chapter_linear-regression/05-linear-regression-concise/questions/free/question_14_coding.md` — LazyLinear parameters are not allocated until the first forward pass. Calling .normal_() and .fill_() on unallocated parameters (lines 75-76 in corrected code) will cause an AttributeError at runtime.
- `02-chapter_linear-regression/05-linear-regression-concise/questions/pro/question_06_application.md` — All three code snippets (PyTorch lines 21-26, TensorFlow lines 31-38, JAX lines 43-49) have a fatal bug: the learning rate parameter `lr` is passed to `__init__` but never stored as `self.lr`. The `co
- `02-chapter_linear-regression/05-linear-regression-concise/questions/pro/question_10_coding.md` — Lines 130-132 in Part A's expected answer attempt to initialize a `nn.LazyLinear` layer before any forward pass. LazyLinear doesn't create weights until the first forward pass (when input dimensions a

### 02-linreg--06-generalization (1)

- `02-chapter_linear-regression/06-generalization/questions/pro/question_09_application.md` — The answer proposes an 80-20 train-test split with a separate 2,000-sample hold-out test set, but the problem statement explicitly states 'Limited data: Cannot afford a separate test set.' The recomme

### 03-linclass--01-softmax-regression (1)

- `03-chapter_linear-classification/01-softmax-regression/questions/free/question_12_coding.md` — Lines 176 and 184 contain trailing backslashes that create syntax errors. Specifically: `print(...)\ ` uses backslash as line continuation inside a function call, which is invalid Python syntax.

### 03-linclass--06-generalization-classification (1)

- `03-chapter_linear-classification/06-generalization-classification/questions/free/question_03_foundational.md` — Multiple Choice question lists two correct answers ('C or D'), but MCQ format requires exactly one defensible correct option. Graders and students cannot determine which answer to select. Asymptotic v

### 03-linclass--07-environment-and-distribution-shift (1)

- `03-chapter_linear-classification/07-environment-and-distribution-shift/questions/free/question_06_easy.md` — The marked answer (B - soft drink naming) is not an example of concept shift. Concept shift refers to when P(y|x) changes or when the definition/boundary of the label itself changes in the statistical

### 04-mlp--01-mlp (1)

- `04-chapter_multilayer-perceptrons/01-mlp/questions/free/question_21_coding.md` — The _setup_quantization() method (lines 171-172) calls torch.quantization.prepare() but never performs the quantization conversion step. The code prepares the model for quantization but leaves it inco

### 04-mlp--02-mlp-implementation (2)

- `04-chapter_multilayer-perceptrons/02-mlp-implementation/questions/free/question_05_application.md` — The corrected code in the answer uses `self.num_inputs` in the forward method (line 63: `X = X.reshape((-1, self.num_inputs))`) but this attribute is never initialized in the __init__ method. The code
- `04-chapter_multilayer-perceptrons/02-mlp-implementation/questions/free/question_10_coding.md` — The expected output (line 191) shows total parameters as 669,450, but the manual calculation in the test code (lines 173-177) yields: (784*512 + 512) + (512*256 + 256) + (256*10 + 10) = 401,920 + 131,

### 04-mlp--03-backprop (3)

- `04-chapter_multilayer-perceptrons/03-backprop/questions/free/question_08_hard.md` — Line 46 contains corrupted mathematical notation: '∑ₖ₍ⱼₐ₀ₚₐₚₚ₝₍ₑ₅ₒₙₐ₍ₗₐₛ₂ₙ' is unreadable garbage, making the gradient formula for skip connections unintelligible.
- `04-chapter_multilayer-perceptrons/03-backprop/questions/pro/application_q07.md` — Step 4 (Parameter update) contains computational errors. The final values for m_hat / (√v_hat + ε) are inconsistent with the bias-corrected values from Steps 1-3. For example, element [0,0] should be
- `04-chapter_multilayer-perceptrons/03-backprop/questions/pro/coding_q03.md` — Line 192 uses invalid context manager fallback: `torch.cuda.amp.autocast() if torch.cuda.is_available() else torch.no_grad()` mixes incompatible context managers. torch.no_grad() does not replicate au

### 04-mlp--07-kaggle-house-price (1)

- `04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/free/question_07_application.md` — Part A numerical answer is wrong. Calculation: (12.1+12.3+11.9+12.2+12.0)/5 = 12.1, then e^12.1 ≈ 181,269, not $174,894. The given answer appears to be off by approximately 3.6%, or equivalently e^12.

### 05-builders--00-all (11)

- `05-chapter_builders-guide/00-all/questions/pro/custom_layer_question_00.md` — File contains only a chapter overview and question distribution table. Missing all required sections: question text, answer options, correct answer, and explanation. This is not a valid question file.
- `05-chapter_builders-guide/00-all/questions/pro/custom_layer_question_09.md` — Tensor dimension mismatch in attention computation (line 107). Q is reshaped to (batch_size, seq_len, num_heads, d_k) but K is (batch_size, key_seq_len, num_heads, d_k). The matmul operation Q @ K.tra
- `05-chapter_builders-guide/00-all/questions/pro/init_param_question_10.md` — Line 3 contains LLM artifact 'Author: MiniMax Agent' which should be replaced with actual author information or removed. Also, lines 144-160 contain a 'Summary' section with generic boilerplate text a
- `05-chapter_builders-guide/00-all/questions/pro/lazy_init_question_00.md` — File contains only header/metadata information (course information and section title) but no actual question content. Missing question text, answer, explanation, and learning objectives beyond the gen
- `05-chapter_builders-guide/00-all/questions/pro/parameters_question_00.md` — This file contains only a question distribution overview header, not an actual exam question. No question content, answer, or explanation to validate.
- `05-chapter_builders-guide/00-all/questions/pro/parameters_question_04.md` — The provided code does NOT implement true parameter sharing. The line `decoder.weight = nn.Parameter(encoder.weight.t())` creates a new Parameter object with a copy of the transposed values, not a sha
- `05-chapter_builders-guide/00-all/questions/pro/parameters_question_09.md` — Line 56 in the gradient checkpointing setup is broken. The code `module = torch.utils.checkpoint.checkpoint(module)` assigns the result to a local loop variable, which has no effect on the actual mode
- `05-chapter_builders-guide/00-all/questions/pro/parameters_question_10.md` — Difficulty Level is set to 'Coding Exercise' instead of an actual difficulty level (e.g., 'Hard', 'Advanced'). Additionally, the file ends with a dangling section header '## APPLICATION QUESTIONS (Med
- `05-chapter_builders-guide/00-all/questions/pro/read_write_question_08.md` — Missing 'import numpy as np' at the top of the code. Line 116 references 'np.ndarray' but numpy is never imported, causing a NameError at runtime.
- `05-chapter_builders-guide/00-all/questions/pro/use_gpu_question_00.md` — This file is a template/header with section descriptions but contains no actual question. It only lists question distribution and headers without any complete question-answer-explanation content.
- `05-chapter_builders-guide/00-all/questions/pro/use_gpu_question_10.md` — Question file ends abruptly with '## CODING EXERCISE' header (line 52) but contains no actual coding exercise content. The metadata declares a Case Study Analysis question, but the file structure is i

### 05-builders--02-parameters (5)

- `05-chapter_builders-guide/02-parameters/questions/free/question_06_application.md` — The SimpleSharedNet implementation does not match the stated requirements. The problem specifies: first hidden layer 100→50, second hidden 50→30, third hidden 30→50 (shared with first). But the soluti
- `05-chapter_builders-guide/02-parameters/questions/free/question_08_application.md` — The question asks to 'reduce memory usage by implementing parameter sharing where possible,' but the provided solution does not achieve any actual memory reduction. The code creates separate shared_25
- `05-chapter_builders-guide/02-parameters/questions/free/question_10_synthesis_analysis.md` — The EdgeParameterStorage._compute_tensor_hash() method (lines 108-109) produces hash collisions. It computes a hash based only on tensor shape and the sum of the first 5 elements: 'f"{tensor.shape}_{t
- `05-chapter_builders-guide/02-parameters/questions/free/question_11_synthesis_analysis.md` — File is labeled as a 'Question' but contains a complete model answer (312 lines). Question should ask students to analyze something; this section tells them how to analyze. The structure should have a
- `05-chapter_builders-guide/02-parameters/questions/free/question_12_coding_exercise.md` — Part B, line 245: `output = torch.mm(x, weight.t()) + bias` uses torch.mm which only supports 2D matrices. The docstring does not restrict x to 2D, and the test function (line 589) passes batched 2D i

### 05-builders--04-lazy-init (2)

- `05-chapter_builders-guide/04-lazy-init/questions/free/question_04_application.md` — The JAX/Flax implementation is not idiomatic and may not work correctly. Creating a plain list in setup (self.layers = [...]) does not properly register layer parameters in Flax's module system. Layer
- `05-chapter_builders-guide/04-lazy-init/questions/free/question_10_coding.md` — The expected solution code in Part A and Part B contains literal `\n` escape sequences embedded within the code blocks instead of actual newlines. For example, line 121 shows: 'self.num_batches_tracke

### 05-builders--05-custom-layer (1)

- `05-chapter_builders-guide/05-custom-layer/questions/free/question_08_hard.md` — The 'dynamic registration approach' (lines 60-62, Option B) shown as an alternative is broken code. Reassigning self.raw_weights in forward() does not properly register it as a parameter for gradient

### 05-builders--06-read-write (2)

- `05-chapter_builders-guide/06-read-write/questions/free/question_09_synthesis_hard.md` — The TensorFlow I/O example (lines 34-38) is inaccurate. The code shows `np.save()` and `np.load()` as TensorFlow's primary I/O method, but TensorFlow uses `tf.saved_model.save()` or `keras.Model.save(
- `05-chapter_builders-guide/06-read-write/questions/free/question_10_coding_exercise.md` — In the ModelManager.save_model_version() method (lines 214 and 221), timestamps are generated using `torch.randint(0, 1000000, (1,)).item()` instead of actual timestamps like `time.time()`. This produ

## Free vs pro, per topic

- **01-preliminaries--02-ndarray:** Free set is more comprehensive (17 questions) with deeper application-level scenarios and better progression to synthesis; Pro set is condensed (12 questions) with valuable multi-framework integration patterns but significant topical overlap on basics with Free.
- **01-preliminaries--03-pandas:** Pro set is significantly stronger with broader cognitive taxonomy (foundational→application→synthesis) and production-focused advanced questions addressing MLOps and preprocessing trade-offs, while free set covers fundamentals thoroughly but plateaus at practical problem-solving without enterprise considerations.
- **01-preliminaries--04-linear-algebra:** Pro set excels at foundational scaffolding with careful notation and concept progression (Q1-5), while free set provides stronger applied depth with real-world scenarios (PCA, large-scale regression, attention mechanisms). Pro has more formatting/metadata issues; free has more conceptual mislabeling issues.
- **01-preliminaries--05-calculus:** Free set (12Q, 8 PASS / 1 FIX / 3 REJECT) covers foundational and basic applications but suffers from three critical defects in coding and answer keys. Pro set (15Q, 13 PASS / 2 FIX / 0 REJECT) maintains all core coverage while adding five advanced topics (loss comparison, gradient descent, optimization strategies, ResNet analysis, numerical methods), providing superior breadth and depth for deep-learning pedagogy.
- **01-preliminaries--06-autograd:** Free set (60% PASS) provides broader practical coverage with 15 questions including valuable debugging and industry analysis, while Pro set (0% PASS, 92% FIX) excels in theoretical depth but is marred by pervasive LLM artifact footers. Combined, both sets provide comprehensive mastery of autograd concepts.
- **01-preliminaries--07-probability:** The pro set is stronger overall with deeper theoretical rigor, explicit probability-statistics distinctions, and better linkage to real-world ML systems. However, the free set has 2 critical code defects while pro/question_06 contains a critical arithmetic error affecting answer validity.
- **01-preliminaries--08-lookup-api:** Pro set is stronger overall with better practical scaffolding and Jupyter integration; Free set offers unique pedagogical depth on *why* exploration matters but lacks cross-framework coverage and team-level considerations present in Pro. A merged curriculum should combine Free's conceptual rigor with Pro's application progressions.
- **02-linreg--01-linear-regression:** The pro set (29 questions) substantially outperforms the free set (14 questions), offering comprehensive coverage of theoretical depth, production systems, and advanced optimization that the free set lacks. While the free set provides solid foundational coverage, the pro set bridges classical statistics and deep learning, making it essential for complete curriculum understanding.
- **02-linreg--05-linear-regression-concise:** Free set (15 questions) is broader and more comprehensive with systematic progression from foundational to synthesis and coding, while pro set (10 questions) is more curated and focused on advanced theoretical analysis. Free excels in learning breadth and debugging practice; pro excels in deep analytical depth.
- **02-linreg--06-generalization:** Pro set significantly stronger: extends Free concepts through focused supplementary files and production-oriented synthesis questions (temporal validation, domain adaptation, healthcare/autonomy scenarios). Free set solid on foundations and practical coding but lacks theoretical depth for real-world generalization challenges.
- **02-linreg--07-weight-decay:** Free set excels at practical skill-building and breadth (20/20 PASS rate, 4 coding exercises, 8 application scenarios), while pro set emphasizes synthesis and theory but has scope and implementation issues (11/14 PASS rate, requiring advanced ML knowledge beyond Chapter 3.7 and production engineering beyond pedagogy). Free is stronger for foundational mastery; pro is stronger for research preparation despite defects.
- **03-linclass--01-softmax-regression:** Pro tier significantly stronger: delivers deeper theoretical foundations (information theory, loss comparisons, learning theory), systematic advanced progression, and rigorous question types (essays, design problems); free tier emphasizes practical applications but lacks theoretical depth and computational/optimization complexity coverage critical at scale.
- **03-linclass--05-softmax-regression-concise:** Free set (93% pass rate) covers foundational concepts with minimal defects; Pro set (81% pass rate) demands integration of multiple professional constraints (scalability, precision trade-offs, production deployment) but carries higher complexity and 3 fixable issues requiring framework API and scope clarifications.
- **03-linclass--06-generalization-classification:** Pro tier substantially stronger: 20 comprehensive questions with structured progression, grading rubrics, and advanced coding exercises (confidence intervals, multiple testing correction). Free tier has solid fundamentals but lacks depth in practical statistical methodology, sample size planning, and systematic theory-to-practice progression.
- **03-linclass--07-environment-and-distribution-shift:** Free set is significantly stronger with 25 questions covering foundational through advanced topics (meta-learning, causal inference, temporal shift, fairness) with comprehensive coding implementations. Pro set has only 7 curated questions with substantial overlap and missing coverage of hard theory, adversarial dynamics, temporal handling, and ethical implications—suitable only as supplementary assessment.
- **04-mlp--01-mlp:** Pro set significantly stronger with 26 questions (vs 21 free), superior structural progression, advanced synthesis topics (transfer learning, research methodology, future predictions), and expertise-level integration of theory with novel applications. Free set excellently serves foundational mastery and practical coding skills but lacks research-oriented and domain-specific advanced coverage.
- **04-mlp--02-mlp-implementation:** Pro set provides better foundational scaffolding with explicit recall questions and scenario-based formats; Free set excels in theoretical depth with gradient flow analysis and comprehensive coding exercises. The sets complement each other: Pro for structured learning progression, Free for deep technical mastery.
- **04-mlp--03-backprop:** Free tier (10 questions) concentrates on medium/hard content without foundational scaffolding, limiting accessibility. Pro tier (26 questions) provides comprehensive cognitive progression from foundational basics through application, coding, and synthesis, with deep integration of backpropagation into realistic engineering constraints (medical diagnostics, autonomous systems, distributed training), delivering substantially superior pedagogical coverage.
- **04-mlp--04-numerical-stability-and-init:** Pro tier provides superior theoretical depth through eigenvalue analysis and research evaluation skills, while free tier excels at foundational progression; both sets have strong practical overlap but pro bridges theory-practice gap more effectively for advanced learners.
- **04-mlp--05-generalization-deep:** The Pro set excels with superior scaffolding (four-level taxonomy), modern theory (NTK connections), and real-world deployment scenarios, while the Free set focuses on deep theoretical synthesis and extended medical applications. Overall, Pro is stronger for practical relevance; Free is stronger for comprehensive theory engagement.
- **04-mlp--06-dropout:** Free set excels at practical debugging fundamentals (12 questions, 66.7% pass); Pro set provides advanced theory and architecture depth (14 questions, 92.9% pass). Both sets complement each other for a balanced curriculum.
- **04-mlp--07-kaggle-house-price:** Free tier prioritizes foundational rigor and cross-validation mechanics (11/13 pass, 1 critical reject); Pro tier emphasizes production-readiness and real-world application (11/15 pass, 4 need refinement but no critical flaws). Pro provides better career preparation; Free better for conceptual mastery.
- **05-builders--00-all:** Only pro-tier questions present (72 total); no free-tier comparison applicable. Free tier has 0 questions in this topic validation set.
- **05-builders--01-model-construction:** Only free variant present in this topic (11 questions total); no pro variant exists, so direct free-vs-pro comparison is not applicable.
- **05-builders--02-parameters:** Only free variant present in this topic; no pro-vs-free comparison applicable. Free variant: 6 PASS, 1 FIX, 5 REJECT.
- **05-builders--03-init-param:** Only free variant present; pro-variant comparison not applicable.
- **05-builders--04-lazy-init:** Only free variant present (10 questions); pro variant has 0 questions. No cross-set comparison applicable.
- **05-builders--05-custom-layer:** Only free tier present; no pro variant to compare. 10 free questions assessed: 8 passing, 1 requiring fixes for misleading explanations, 1 rejected for broken code.
- **05-builders--06-read-write:** Only free variant questions present (10 free, 0 pro); no cross-set comparison applicable.
- **05-builders--07-use-gpu:** Only free-variant questions present (12 total: 8 PASS, 4 FIX, 0 REJECT); pro-variant comparison not applicable.

## Recommended production gate

1. **Drop or rewrite the 52 rejected questions** (wrong answer keys and broken code are the dominant causes — these would directly mis-grade students).
2. **Apply the suggested edits to the 158 FIX questions** — most are single-line answer-key corrections, code fixes, or artifact removal; each per-topic report lists concrete suggested fixes.
3. **Strip 'MiniMax Agent' footers and normalize metadata** repo-wide (scriptable).
4. **Deduplicate** using the OVERLAP sections of per-topic reports plus `lint.json` near-duplicate pairs; prefer the pro variant where reports judge it stronger, keeping unique free questions (esp. debugging-style ones).
5. **Rebalance Chapter 5**: split the `00-all` pro bundle into per-topic folders and regenerate/repair its weakest questions before release.
6. Optionally re-check the ~10% coding questions by *executing* their code — reading-based tracing was used here and tends to under-catch subtle output errors.

## Appendix — FIX questions (one-line summary)

### 01-preliminaries--02-ndarray (9)

- `01-chapter_preliminaries/02 - ndarray/questions/free/question_02_foundational.md` — Questions 2 and 3 use awkward placeholder notation `_________((shape))` with double parentheses, which is confusing since the actual syntax uses single parenthe
- `01-chapter_preliminaries/02 - ndarray/questions/free/question_04_foundational.md` — The explanation states that `:2` in option B is 'less common in practice' compared to `0:2` in option A, but this is inaccurate. These are semantically identica
- `01-chapter_preliminaries/02 - ndarray/questions/free/question_07_application.md` — Part B lists 'Slice assignment: X[:] = X + Y' as a memory-efficient in-place alternative. However, this is incorrect. X = X + Y still creates a new tensor for t
- `01-chapter_preliminaries/02 - ndarray/questions/free/question_14_synthesis.md` — Part D makes specific quantitative claims about performance (2-3x faster, 75% smaller, <10ms vs >15ms) without noting these are hardware-dependent estimates. Th
- `01-chapter_preliminaries/02 - ndarray/questions/free/question_16_coding.md` — In Part C (test function), lines 139-145 attempt to compare the corrected batch normalization with PyTorch's BatchNorm1d in eval mode. However, BatchNorm1d in e
- `01-chapter_preliminaries/02 - ndarray/questions/free/question_17_coding.md` — In Part D (test function), line 226, the reference implementation at lines 220-223 does not handle the epsilon for numerical stability the same way as the main
- `01-chapter_preliminaries/02 - ndarray/questions/pro/question_10_synthesis.md` — The sample answer provided is 120+ lines long, which is excellent for grading but may be overwhelming in terms of expected answer length. Students may be unsure
- `01-chapter_preliminaries/02 - ndarray/questions/pro/question_11_synthesis.md` — This complex design problem significantly exceeds the scope of Chapter 2 (NDArray/Preliminaries). It assumes deep knowledge of multiple ML frameworks (PyTorch,
- `01-chapter_preliminaries/02 - ndarray/questions/pro/question_12_coding.md` — The code at line 268-270 wraps gradients in a list only if it's not already a list, but then passes it to `efficient_batch_update()` which always expects a list

### 01-preliminaries--03-pandas (2)

- `01-chapter_preliminaries/03 - pandas/questions/pro/question_09_medium_application.md` — The expected output table (lines 82-89) is factually incorrect. The table shows both Subject_nan and Previous_Grade_nan columns, but the input data has no missi
- `01-chapter_preliminaries/03 - pandas/questions/pro/question_13_coding_medium.md` — In the corrected code (line 99 area), the comment says 'index 2, not 3' but this is actually correct. However, the overall flow assumes targets contains no miss

### 01-preliminaries--04-linear-algebra (8)

- `01-chapter_preliminaries/04 - linear-algebra/questions/free/question_05_application_medium.md` — Part 5 asks for 'correlation' but the code computes covariance. The formula (centered_temps @ centered_temps.T) / 29 produces an unnormalized covariance matrix.
- `01-chapter_preliminaries/04 - linear-algebra/questions/free/question_08_synthesis_hard.md` — Computational complexity calculations in section 2 contain arithmetic errors. Line 105 states O(500 × 1000²) + O(500³) when it should be O(1000 × 500²) + O(500³
- `01-chapter_preliminaries/04 - linear-algebra/questions/free/question_09_synthesis_hard.md` — Computational complexity calculations contain significant arithmetic errors. Line 105 states 'O(n*d^2) = O(10^10)' but with n=100,000 and d=10,000, this should
- `01-chapter_preliminaries/04 - linear-algebra/questions/pro/question_04_symmetric_matrix.md` — LaTeX escaping error in matrix notation. Lines 15, 17, 19, 21 contain triple backslashes (\\\) for matrix row separation, which should be double backslashes (\\
- `01-chapter_preliminaries/04 - linear-algebra/questions/pro/question_05_tensor_order.md` — Declared question type is 'Multiple Choice with Multiple Answers' but the actual format presents four mutually exclusive matching options (1-A/2-B/3-C/4-D forma
- `01-chapter_preliminaries/04 - linear-algebra/questions/pro/question_08_vector_norms.md` — In Part b, the L₂ norm is stated as '≈ 13.78' but the calculation shows √194 ≈ 13.93. The correct value is approximately 13.928, not 13.78.
- `01-chapter_preliminaries/04 - linear-algebra/questions/pro/question_15_numerical_stability.md` — Part d states '12 parameters instead of 9, but with better structure' when factorizing W = UV^T with U ∈ R^(3×2) and V ∈ R^(3×2). However, this factorization ac
- `01-chapter_preliminaries/04 - linear-algebra/questions/pro/question_16_debug_code.md` — Bug line number reference in part (a) is off: 'Bug 1 (Line 17)' should be 'Bug 1 (Line 34)' because the function definition starts at line 16, making the torch.

### 01-preliminaries--05-calculus (3)

- `01-chapter_preliminaries/05 - calculus/questions/free/question_05_application.md` — Question references 'from the chapter example' and 'shown in the chapter' without sufficient context. While chapter references are normal, the specific function
- `01-chapter_preliminaries/05 - calculus/questions/pro/question_03.md` — LaTeX formula on line 26 contains unwanted escape sequences: `{x}\_{i}` appears instead of properly formatted `x_i`. This may render incorrectly in some viewers
- `01-chapter_preliminaries/05 - calculus/questions/pro/question_11.md` — Lines 82-102 contain multiple false starts, self-corrections, and uncertain recalculations in the explanation section. While mathematically correct by the end,

### 01-preliminaries--06-autograd (15)

- `01-chapter_preliminaries/06 - autograd/questions/free/question_04_foundational.md` — The question tests recall of which specific frameworks are covered in the chapter rather than understanding autograd principles. This shifts the question from t
- `01-chapter_preliminaries/06 - autograd/questions/free/question_10_application.md` — Part C pseudocode mixes single-sample and batch processing without clear distinction. The training loop processes individual samples but applies criterion() on
- `01-chapter_preliminaries/06 - autograd/questions/free/question_13_synthesis.md` — Question 13 asks students to conduct an 'impact analysis' and make '2030 predictions' about quantum computing, neuromorphic hardware, and emerging domains. This
- `01-chapter_preliminaries/06 - autograd/questions/free/question_14_coding_basic.md` — Part D shows code in a try-except block that 'will FAIL', but the accompanying explanation comment says it will fail with 'grad can be implicitly created only f
- `01-chapter_preliminaries/06 - autograd/questions/pro/question_01_foundational_autograd_definition.md` — Footer contains LLM artifact: '*MiniMax Agent - Educational Content Creator*' should be removed.
- `01-chapter_preliminaries/06 - autograd/questions/pro/question_02_foundational_computational_graph.md` — Footer contains LLM artifact: '*MiniMax Agent - Educational Content Creator*' should be removed.
- `01-chapter_preliminaries/06 - autograd/questions/pro/question_03_foundational_basic_steps.md` — Footer contains LLM artifact: '*MiniMax Agent - Educational Content Creator*' should be removed.
- `01-chapter_preliminaries/06 - autograd/questions/pro/question_04_foundational_framework_differences.md` — Footer contains LLM artifact: '*MiniMax Agent - Educational Content Creator*' should be removed.
- `01-chapter_preliminaries/06 - autograd/questions/pro/question_05_application_gradient_calculation.md` — Footer contains LLM artifact: '*MiniMax Agent - Educational Content Creator*' should be removed.
- `01-chapter_preliminaries/06 - autograd/questions/pro/question_06_application_non_scalar_gradients.md` — Contains LLM artifact footer '*MiniMax Agent - Educational Content Creator*' that should be removed
- `01-chapter_preliminaries/06 - autograd/questions/pro/question_07_application_detaching_computation.md` — Contains LLM artifact footer '*MiniMax Agent - Educational Content Creator*' that should be removed
- `01-chapter_preliminaries/06 - autograd/questions/pro/question_08_application_dynamic_control_flow.md` — Contains LLM artifact footer '*MiniMax Agent - Educational Content Creator*' that should be removed
- `01-chapter_preliminaries/06 - autograd/questions/pro/question_09_application_gradient_debugging.md` — Contains LLM artifact footer '*MiniMax Agent - Educational Content Creator*' that should be removed
- `01-chapter_preliminaries/06 - autograd/questions/pro/question_10_synthesis_autograd_tradeoffs.md` — Contains LLM artifact footer '*MiniMax Agent - Educational Content Creator*' that should be removed
- `01-chapter_preliminaries/06 - autograd/questions/pro/question_12_coding_practical_implementation.md` — Line 300 contains LLM artifact footer: '*MiniMax Agent - Educational Content Creator*' which should be removed.

### 01-preliminaries--07-probability (3)

- `01-chapter_preliminaries/07 - probability/questions/free/question_13_synthesis.md` — Question requires expertise in sensor fusion, Kalman filtering, particle filtering, and autonomous vehicle system design that extends significantly beyond d2l.a
- `01-chapter_preliminaries/07 - probability/questions/pro/question_13_synthesis.md` — The opening states 'The D2L.ai chapter mentions that expectation and variance calculations connect to Markowitz portfolio theory' without verifying this is actu
- `01-chapter_preliminaries/07 - probability/questions/pro/question_16_coding.md` — Estimated time of 15 minutes appears underestimated for an 11-point problem involving debugging multiple classes, analyzing convergence patterns, and implementi

### 01-preliminaries--08-lookup-api (7)

- `01-chapter_preliminaries/08 - lookup-api/questions/free/question_04_foundational.md` — The question tests recall of what frameworks the chapter demonstrates (trivia about the text) rather than understanding of the lookup API concept itself. Studen
- `01-chapter_preliminaries/08 - lookup-api/questions/free/question_08_application.md` — Line 12 lists 'dir(np.random) (MXNet)' but 'np' is NumPy, not MXNet. This is the same framework confusion as Question 6. The question asks about comparing frame
- `01-chapter_preliminaries/08 - lookup-api/questions/free/question_10_synthesis.md` — Line 40: 'signature = help(function)' is not valid Python—help() prints to stdout and returns None. This should be labeled as pseudocode or replaced with inspec
- `01-chapter_preliminaries/08 - lookup-api/questions/pro/question_04_foundational.md` — The example code uses invalid Python syntax. The lines 'tensor([1., 1., 1., 1.]) = torch.ones(4)' and 'tensor([[1., 1., 1.], [1., 1., 1.]]) = torch.ones(2, 3)'
- `01-chapter_preliminaries/08 - lookup-api/questions/pro/question_06_application.md` — Reference to 'Chapter 2.7 Documentation' may not align with the actual d2l.ai book structure. The d2l book does not have a standard 'Chapter 2.7' for documentat
- `01-chapter_preliminaries/08 - lookup-api/questions/pro/question_07_application.md` — Reference to 'Chapter 2.7 Documentation' may not align with the actual d2l.ai book structure.
- `01-chapter_preliminaries/08 - lookup-api/questions/pro/question_08_application.md` — Reference to 'Chapter 2.7 Documentation' may not align with the actual d2l.ai book structure.

### 02-linreg--01-linear-regression (4)

- `02-chapter_linear-regression/01-linear-regression/questions/free/question_04_foundational.md` — Question type listed as 'Multiple Choice' but the question uses 'Select all that apply' format, which is a variant of multiple choice. The metadata should be mo
- `02-chapter_linear-regression/01-linear-regression/questions/free/question_06_application.md` — Question type is declared as 'Scenario-based Multiple Choice' but the actual question format is a ranking/free-response exercise (rank options from most to leas
- `02-chapter_linear-regression/01-linear-regression/questions/free/question_11_synthesis.md` — Question type declared as 'Design Problem' in metadata but labeled 'Synthesis & Analysis' in title. The content is primarily analysis/explanation rather than de
- `02-chapter_linear-regression/01-linear-regression/questions/pro/question_29_advanced_optimization.md` — Line 139 initializes `self.stopped_epoch = 0` (an integer), but line 156 sets it to `True` (a boolean). This type inconsistency is used on line 400 where `early

### 02-linreg--05-linear-regression-concise (4)

- `02-chapter_linear-regression/05-linear-regression-concise/questions/free/question_02_foundational.md` — The fill-in-the-blank format with three consecutive blanks (__________ __________ __________) for 'Mean Squared Error' is ambiguous. It's unclear whether studen
- `02-chapter_linear-regression/05-linear-regression-concise/questions/free/question_05_application.md` — The answer states 'Input dimension can vary (typically 2 features in the example)' without clearly specifying which example or context. For students studying th
- `02-chapter_linear-regression/05-linear-regression-concise/questions/pro/question_05_application.md` — In Part B, the explanation for why humidity predictions are less accurate is imprecise. The statement 'MSE loss gives equal weight to both, but larger values do
- `02-chapter_linear-regression/05-linear-regression-concise/questions/pro/question_08_synthesis.md` — Line 89 uses `X.fillna(method='ffill', limit=3)` which is deprecated in pandas 2.0+. The `method` parameter format is outdated. This will generate deprecation w

### 02-linreg--06-generalization (4)

- `02-chapter_linear-regression/06-generalization/questions/free/question_10_synthesis.md` — The question requests a 400-500 word essay, but the model answer is provided as bullet-point framework/rubric rather than a complete prose essay. Students follo
- `02-chapter_linear-regression/06-generalization/questions/pro/question_11_synthesis.md` — The answer references generic 'd2l.ai concepts' and 'generalization principles' without naming specific chapters or sections where students should have learned
- `02-chapter_linear-regression/06-generalization/questions/pro/question_12_synthesis_complexity_tradeoffs.md` — For Application 1, the answer recommends 'Regularized linear models' for 200 features + 50K samples. While Elastic Net is sound, the answer does not address tha
- `02-chapter_linear-regression/06-generalization/questions/pro/question_13_coding.md` — Task 2B (L2 Regularization) trains for 500 epochs, while Task 2A (Early Stopping) trains up to 2000 epochs, and the buggy baseline trains 2000 epochs. Comparing

### 02-linreg--07-weight-decay (3)

- `02-chapter_linear-regression/07-weight-decay/questions/pro/question_10_synthesis.md` — Typo on line 198: 'objectuves' should be 'objectives'
- `02-chapter_linear-regression/07-weight-decay/questions/pro/question_12_synthesis.md` — Question assumes extensive knowledge of advanced ML techniques not covered in d2l.ai Chapter 3.7: focal loss, adversarial training, spectral normalization, know
- `02-chapter_linear-regression/07-weight-decay/questions/pro/question_14_coding.md` — While adaptive weight decay is chapter-relevant, the complete implementation requires knowledge of: custom optimizer wrappers, checkpoint/state management, earl

### 03-linclass--01-softmax-regression (1)

- `03-chapter_linear-classification/01-softmax-regression/questions/pro/question_03_softmax_properties.md` — Line 43 uses non-standard mathematical notation (ᵩ phi symbol) instead of conventional notation (n, k) for denoting number of classes. This inconsistency with s

### 03-linclass--05-softmax-regression-concise (4)

- `03-chapter_linear-classification/05-softmax-regression-concise/questions/free/question_09.md` — Part B mentions `from_logits=True` parameter for `F.cross_entropy`, but this parameter does not exist in PyTorch's cross_entropy function. This is a TensorFlow/
- `03-chapter_linear-classification/05-softmax-regression-concise/questions/pro/question_05_foundational.md` — Line 42 shows incorrect TensorFlow API: tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True) is for integer (sparse) labels, not one-hot encoded labe
- `03-chapter_linear-classification/05-softmax-regression-concise/questions/pro/question_06_application.md` — References 'Exercise 1' and 'the material's discussion of number formats' without specifics. For a student who studied the chapter, they should know if BFLOAT16
- `03-chapter_linear-classification/05-softmax-regression-concise/questions/pro/question_16_coding.md` — Hierarchical Softmax implementations (both PyTorch lines 205-232 and TensorFlow lines 235-250) are incomplete. Critical methods _traverse_tree() and a complete

### 03-linclass--06-generalization-classification (2)

- `03-chapter_linear-classification/06-generalization-classification/questions/free/question_11_synthesis.md` — Type declared as 'Design Problem' but filename is 'question_11_synthesis.md' and learning objective mentions 'Design solutions...' which aligns with synthesis.
- `03-chapter_linear-classification/06-generalization-classification/questions/pro/question_09_application.md` — Part A explicitly asks students to recall a specific numerical value from the textbook ('According to the text, approximately how many test examples are needed.

### 03-linclass--07-environment-and-distribution-shift (10)

- `03-chapter_linear-classification/07-environment-and-distribution-shift/questions/free/question_12_medium.md` — The confusion matrix in the question (lines 16-20) has awkward line breaks where 'Predicted' is split vertically as 'P', 'r', 'e', 'd' on separate lines. This r
- `03-chapter_linear-classification/07-environment-and-distribution-shift/questions/free/question_23_hard.md` — Line 42: HiddenMarkovModel(n_states=3) is not a standard library class. There is no import statement and this class does not exist in PyTorch, scikit-learn, or
- `03-chapter_linear-classification/07-environment-and-distribution-shift/questions/free/question_25_coding.md` — Line 130-131: The comment states 'rows=predictions, columns=true labels' but sklearn.metrics.confusion_matrix(y_true, y_pred) actually returns rows indexed by y
- `03-chapter_linear-classification/07-environment-and-distribution-shift/questions/pro/question_01.md` — Contains LLM artifact footer '*Author: MiniMax Agent*' which should be removed
- `03-chapter_linear-classification/07-environment-and-distribution-shift/questions/pro/question_05.md` — Contains LLM artifact footer '*Author: MiniMax Agent*' which should be removed
- `03-chapter_linear-classification/07-environment-and-distribution-shift/questions/pro/question_10.md` — Contains LLM artifact footer '*Author: MiniMax Agent*' which should be removed
- `03-chapter_linear-classification/07-environment-and-distribution-shift/questions/pro/question_15.md` — Contains LLM artifact footer '*Author: MiniMax Agent*' which should be removed
- `03-chapter_linear-classification/07-environment-and-distribution-shift/questions/pro/question_20.md` — Contains LLM artifact footer '*Author: MiniMax Agent*' which should be removed
- `03-chapter_linear-classification/07-environment-and-distribution-shift/questions/pro/question_23.md` — LLM artifact in footer: 'Author: MiniMax Agent' should be removed or replaced with appropriate attribution
- `03-chapter_linear-classification/07-environment-and-distribution-shift/questions/pro/question_25.md` — LLM artifact in footer: 'Author: MiniMax Agent' should be removed or replaced with appropriate attribution

### 04-mlp--01-mlp (6)

- `04-chapter_multilayer-perceptrons/01-mlp/questions/free/question_02_foundational.md` — Grammatical inconsistency in the correct answer. The word 'affine' should be preceded by 'an' (not 'a') in both instances since it begins with a vowel sound. Cu
- `04-chapter_multilayer-perceptrons/01-mlp/questions/free/question_15_synthesis.md` — The sample answer appears to be approximately 350-400 words, potentially falling short of the stated requirement to write 400-600 words. This could mislead stud
- `04-chapter_multilayer-perceptrons/01-mlp/questions/free/question_18_synthesis.md` — Line 238 references method `self.full_ensemble_predict(sensor_data)` which is not defined in the AutonomousVehiclePerceptionEnsemble class. This incomplete stub
- `04-chapter_multilayer-perceptrons/01-mlp/questions/pro/question_14_application.md` — The question text contains unprofessional meta-commentary: 'Wait, let me recalculate for the budget constraint...' This conversational phrasing is inappropriate
- `04-chapter_multilayer-perceptrons/01-mlp/questions/pro/question_18_application.md` — The claim that Architecture B 'would likely perform better for complex image patterns' is presented with more certainty than empirically justified. For fully-co
- `04-chapter_multilayer-perceptrons/01-mlp/questions/pro/question_25_coding.md` — Difficulty level labeled 'Basic to Medium (Coding)' but the full implementation scope (custom classes, plotting, gradient analyzer, advisor function) is more ap

### 04-mlp--02-mlp-implementation (2)

- `04-chapter_multilayer-perceptrons/02-mlp-implementation/questions/pro/question_07_application.md` — The question references 'patterns observed from the chapter' but doesn't specify which chapter sections demonstrate each framework's use. Students should know f
- `04-chapter_multilayer-perceptrons/02-mlp-implementation/questions/pro/question_10_coding.md` — Bug 4 is inconsistently labeled. The buggy code comments say 'Bug 4: Incorrect dataset setup', but the answer key explanation is titled 'Bug 4: Missing Model Re

### 04-mlp--03-backprop (6)

- `04-chapter_multilayer-perceptrons/03-backprop/questions/free/question_10_coding.md` — Lines 262-283 (gradient_check function): The function attempts to modify a flattened parameter view expecting changes to propagate, but PyTorch views may not wo
- `04-chapter_multilayer-perceptrons/03-backprop/questions/pro/application_q01.md` — The explanation states the linear transformation as 'z = W^T * a_prev + b', but the provided code uses 'np.dot(a_prev, W) + b' without transpose. While both con
- `04-chapter_multilayer-perceptrons/03-backprop/questions/pro/application_q10.md` — The backward pass implementation is incomplete and potentially incorrect. The gradient computation for dx lacks the proper chain rule application through the no
- `04-chapter_multilayer-perceptrons/03-backprop/questions/pro/synthesis_q01.md` — Mixed precision training speedup claim is overstated. Stating '10-20% speedup on modern GPUs with Tensor Cores' is misleading. Mixed precision training on V100
- `04-chapter_multilayer-perceptrons/03-backprop/questions/pro/synthesis_q03.md` — Memory overhead comparison is incorrect. The text states '2x memory overhead compared to SGD, but 33% reduction vs. storing full gradient history.' This is cont
- `04-chapter_multilayer-perceptrons/03-backprop/questions/pro/synthesis_q05.md` — Line 155: The `MultiObjectiveLoss.compute_loss()` method references `self.model` for computing the speed penalty, but `self.model` is never initialized in `__in

### 04-mlp--04-numerical-stability-and-init (3)

- `04-chapter_multilayer-perceptrons/04-numerical-stability-and-init/questions/free/question_08_synthesis.md` — Line 169 theorem statement claims to maintain 'E[||∇W^(l)||²] ≈ constant across layers' but the proof derivation at lines 193-197 shows gradient variance decrea
- `04-chapter_multilayer-perceptrons/04-numerical-stability-and-init/questions/free/question_10_coding.md` — In `run_training_experiment` function (lines 224-242), the gradient analysis sequence is broken. Line 226 calls `analyze_gradients()` which computes gradients i
- `04-chapter_multilayer-perceptrons/04-numerical-stability-and-init/questions/pro/question_08_comprehensive_strategy.md` — Task 2 (Bias Initialization section) mentions 'For the final layer, small positive bias (0.01) can help with initial softmax stability' but the implementation c

### 04-mlp--05-generalization-deep (1)

- `04-chapter_multilayer-perceptrons/05-generalization-deep/questions/pro/question_10_coding.md` — Part C experiments setup (lines 145-151) references 'dropout_rate' in the experiments dict, but the train_with_regularization function signature does not accept

### 04-mlp--06-dropout (5)

- `04-chapter_multilayer-perceptrons/06-dropout/questions/free/question_04_application.md` — The explanation claims 'A common choice is to set a lower dropout probability closer to the input layer' but then acknowledges 'The example in the material uses
- `04-chapter_multilayer-perceptrons/06-dropout/questions/free/question_05_application.md` — The explanation contains a logical contradiction. It states that 'Large train-validation gap suggests the network is still overfitting despite dropout' and 'The
- `04-chapter_multilayer-perceptrons/06-dropout/questions/free/question_09_synthesis.md` — The pseudocode for the adaptive spatial dropout function (line 70) lacks bounds checking. The expression 'spatial_dropout_prob = base_prob * (1 - adaptation_rat
- `04-chapter_multilayer-perceptrons/06-dropout/questions/free/question_12_coding.md` — In the scheduled dropout test (line 169), drop rate is measured using `(output == 0).sum()` on floating-point tensors. This is unreliable because: (1) floating-
- `04-chapter_multilayer-perceptrons/06-dropout/questions/pro/question_13_coding_pytorch_implementation.md` — Part B's bug identification is confusing. The answer labels Bug 1 as 'Incorrect mask generation' but then explains the line is actually CORRECT. The original bu

### 04-mlp--07-kaggle-house-price (5)

- `04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/free/question_13_coding.md` — In the 'Expected Solution' section at line 328-329, the cross_validate method's summary statistics calculation has the same bug as Question 12. The loop iterate
- `04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/pro/question_03_foundational.md` — Question tests recall of specific implementation details from the chapter (5 folds, 10 epochs) rather than testing conceptual understanding of cross-validation
- `04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/pro/question_04_application.md` — In step 2 (Feature Standardization), the statement 'Set any remaining NaN values to 0' is awkward because NaN values should ideally be handled before standardiz
- `04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/pro/question_05_application.md` — Option B (10-fold cross-validation) could be defensible. The explanation rejects it on the grounds that '120 examples per validation fold may be too small for r
- `04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/pro/question_10_coding_medium.md` — The explanation of Bug 4 states 'Function processes data but doesn't split back' but the buggy code does return three separate arrays (train/test). The actual i

### 05-builders--00-all (41)

- `05-chapter_builders-guide/00-all/questions/pro/custom_layer_question_01.md` — Author field contains 'MiniMax Agent', which is an LLM artifact and should not appear in a course question document.
- `05-chapter_builders-guide/00-all/questions/pro/custom_layer_question_02.md` — Author field contains 'MiniMax Agent', which is an LLM artifact and should not appear in a course question document.
- `05-chapter_builders-guide/00-all/questions/pro/custom_layer_question_03.md` — Author field contains 'MiniMax Agent', which is an LLM artifact and should not appear in a course question document.
- `05-chapter_builders-guide/00-all/questions/pro/custom_layer_question_04.md` — Author field contains 'MiniMax Agent', which is an LLM artifact and should not appear in a course question document.
- `05-chapter_builders-guide/00-all/questions/pro/custom_layer_question_10.md` — LLM artifact: "MiniMax Agent" appears as author on line 3. This is a telltale artifact of code-generation systems and should be replaced with an actual author n
- `05-chapter_builders-guide/00-all/questions/pro/init_param_question_01.md` — LLM artifact: "MiniMax Agent" appears as author on line 3. This is a telltale artifact of code-generation systems and should be replaced with an actual author n
- `05-chapter_builders-guide/00-all/questions/pro/init_param_question_02.md` — LLM artifact: "MiniMax Agent" appears as author on line 3. This is a telltale artifact of code-generation systems and should be replaced with an actual author n
- `05-chapter_builders-guide/00-all/questions/pro/init_param_question_03.md` — LLM artifact: "MiniMax Agent" appears as author on line 3. This is a telltale artifact of code-generation systems and should be replaced with an actual author n
- `05-chapter_builders-guide/00-all/questions/pro/init_param_question_04.md` — LLM artifact: "MiniMax Agent" appears as author on line 3. This is a telltale artifact of code-generation systems and should be replaced with an actual author n
- `05-chapter_builders-guide/00-all/questions/pro/lazy_init_question_01.md` — Line 3 contains LLM artifact 'Author: MiniMax Agent' which should be replaced with actual author information or removed.
- `05-chapter_builders-guide/00-all/questions/pro/lazy_init_question_02.md` — Line 3 contains LLM artifact 'Author: MiniMax Agent' which should be replaced with actual author information or removed.
- `05-chapter_builders-guide/00-all/questions/pro/lazy_init_question_03.md` — Line 3 contains LLM artifact 'Author: MiniMax Agent' which should be replaced with actual author information or removed.
- `05-chapter_builders-guide/00-all/questions/pro/lazy_init_question_04.md` — Line 3 contains 'Author: MiniMax Agent' which is an LLM artifact and should be removed or replaced with actual author attribution.
- `05-chapter_builders-guide/00-all/questions/pro/lazy_init_question_05.md` — Line 3 contains 'Author: MiniMax Agent' which is an LLM artifact.
- `05-chapter_builders-guide/00-all/questions/pro/lazy_init_question_06.md` — Line 3 contains 'Author: MiniMax Agent' which is an LLM artifact.
- `05-chapter_builders-guide/00-all/questions/pro/lazy_init_question_07.md` — Line 3 contains 'Author: MiniMax Agent' which is an LLM artifact.
- `05-chapter_builders-guide/00-all/questions/pro/model_construction_question_01.md` — Contains LLM artifact 'Author: MiniMax Agent' which should be replaced with actual author attribution or removed.
- `05-chapter_builders-guide/00-all/questions/pro/model_construction_question_02.md` — Contains LLM artifact 'Author: MiniMax Agent' which should be replaced with actual author attribution or removed.
- `05-chapter_builders-guide/00-all/questions/pro/model_construction_question_03.md` — Contains LLM artifact 'Author: MiniMax Agent' which should be replaced with actual author attribution or removed.
- `05-chapter_builders-guide/00-all/questions/pro/model_construction_question_04.md` — Contains LLM artifact 'Author: MiniMax Agent' which should be replaced with actual author attribution or removed.
- `05-chapter_builders-guide/00-all/questions/pro/model_construction_question_05.md` — Contains LLM artifact 'Author: MiniMax Agent' which should be replaced with actual author attribution or removed.
- `05-chapter_builders-guide/00-all/questions/pro/model_construction_question_06.md` — Author field contains LLM artifact 'MiniMax Agent' instead of a real name or blank
- `05-chapter_builders-guide/00-all/questions/pro/model_construction_question_07.md` — Author field contains LLM artifact 'MiniMax Agent'
- `05-chapter_builders-guide/00-all/questions/pro/model_construction_question_09.md` — Line 129: Using torch.cuda.amp.autocast() as a context manager inside the forward() method is unconventional and suggests misunderstanding of when autocast shou
- `05-chapter_builders-guide/00-all/questions/pro/model_construction_question_10.md` — The _get_activation() method creates new activation module instances on every forward pass instead of pre-constructing them during __init__. This is inefficient
- `05-chapter_builders-guide/00-all/questions/pro/parameters_question_01.md` — Author field lists 'MiniMax Agent', which is an LLM artifact that should not appear in production materials.
- `05-chapter_builders-guide/00-all/questions/pro/parameters_question_02.md` — Author field lists 'MiniMax Agent', which is an LLM artifact.
- `05-chapter_builders-guide/00-all/questions/pro/parameters_question_03.md` — Author field lists 'MiniMax Agent', which is an LLM artifact.
- `05-chapter_builders-guide/00-all/questions/pro/parameters_question_05.md` — Author field contains 'MiniMax Agent' which appears to be an LLM-generated artifact. Should be replaced with an actual author name or removed.
- `05-chapter_builders-guide/00-all/questions/pro/read_write_question_01.md` — Author field displays 'MiniMax Agent', an LLM artifact.
- `05-chapter_builders-guide/00-all/questions/pro/read_write_question_02.md` — Author field displays 'MiniMax Agent', an LLM artifact.
- `05-chapter_builders-guide/00-all/questions/pro/read_write_question_03.md` — File ends with dangling section header '## APPLICATION QUESTIONS (Medium)' with only '#' beneath it—indicates incomplete content or formatting corruption.
- `05-chapter_builders-guide/00-all/questions/pro/read_write_question_04.md` — File ends with a trailing '#' character, indicating incomplete formatting or corruption.
- `05-chapter_builders-guide/00-all/questions/pro/use_gpu_question_01.md` — Author attribution 'MiniMax Agent' is an LLM artifact that should be removed or replaced with actual author name.
- `05-chapter_builders-guide/00-all/questions/pro/use_gpu_question_02.md` — Author attribution 'MiniMax Agent' is an LLM artifact that should be removed or replaced with actual author name.
- `05-chapter_builders-guide/00-all/questions/pro/use_gpu_question_03.md` — Author attribution 'MiniMax Agent' is an LLM artifact that should be removed or replaced with actual author name.
- `05-chapter_builders-guide/00-all/questions/pro/use_gpu_question_04.md` — Author attribution 'MiniMax Agent' is an LLM artifact that should be removed or replaced with actual author name.
- `05-chapter_builders-guide/00-all/questions/pro/use_gpu_question_05.md` — Author field contains 'MiniMax Agent', an LLM artifact that should be replaced with a real name or removed.
- `05-chapter_builders-guide/00-all/questions/pro/use_gpu_question_06.md` — Author field contains 'MiniMax Agent', an LLM artifact.
- `05-chapter_builders-guide/00-all/questions/pro/use_gpu_question_07.md` — Author field contains 'MiniMax Agent', an LLM artifact.
- `05-chapter_builders-guide/00-all/questions/pro/use_gpu_question_08.md` — Author field contains 'MiniMax Agent', an LLM artifact.

### 05-builders--01-model-construction (2)

- `05-chapter_builders-guide/01-model-construction/questions/free/question_03_application.md` — Question presents a traditional multiple-choice format with single-select options (A, B, C, D), but marks both A and B as correct answers. This creates ambiguit
- `05-chapter_builders-guide/01-model-construction/questions/free/question_06_application.md` — The while loop at line 86 lacks iteration safety. While the division-by-2 strategy will eventually converge mathematically, there's no explicit safeguard (e.g.,

### 05-builders--02-parameters (1)

- `05-chapter_builders-guide/02-parameters/questions/free/question_07_application.md` — Line 126 contains escaped quotes in the docstring (\"Pretty print...) which are unnecessarily escaped in a regular string. Should use plain quotes or triple-quo

### 05-builders--03-init-param (1)

- `05-chapter_builders-guide/03-init-param/questions/free/question_09_synthesis.md` — The CNN initialization formula description states 'σ = sqrt(2 / (fan_in * kernel_size))' in section 1, but the implementation code on line 99 uses 'std = math.s

### 05-builders--04-lazy-init (1)

- `05-chapter_builders-guide/04-lazy-init/questions/free/question_09_synthesis.md` — Multiple critical methods in the expected answer pseudocode are left as empty stubs with only `pass` statements (_expand_initialization at line 113, _trigger_me

### 05-builders--05-custom-layer (1)

- `05-chapter_builders-guide/05-custom-layer/questions/free/question_02_easy.md` — The marked answer (True) is misleading. While frameworks do provide parameter management tools, they only work for parameters properly wrapped in nn.Parameter()

### 05-builders--07-use-gpu (4)

- `05-chapter_builders-guide/07-use-gpu/questions/free/question_02_foundational.md` — The statement that JAX and TensorFlow may default to GPU is factually incorrect. JAX, like PyTorch, defaults to CPU device placement unless explicitly moved. Te
- `05-chapter_builders-guide/07-use-gpu/questions/free/question_06_application.md` — Option D's TensorFlow syntax is non-standard. The code `with try_gpu(): X = tf.zeros((5, 3))` assumes `try_gpu()` returns a context manager, but standard Tensor
- `05-chapter_builders-guide/07-use-gpu/questions/free/question_08_application.md` — Solution B (line 84) includes the comment 'More efficient device transfer' but doesn't fully explain that the efficiency gain comes from combining `pin_memory=T
- `05-chapter_builders-guide/07-use-gpu/questions/free/question_12_coding.md` — The question asks students to implement cross-framework GPU management (PyTorch + TensorFlow), but the d2l.ai chapter 07-use-gpu focuses on PyTorch only. Studen

---
*Generated by the validate-questions workflow (413 subagents, adversarially verified). Per-question detail: `validation/reports/`. Raw data: `validation/results-full.json`, `validation/lint.json`.*