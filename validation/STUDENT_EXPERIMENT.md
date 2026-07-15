# Student Experiment — simulated 3rd-year students take every test

**Method.** All answer keys and explanations were stripped from the question files, producing answer-free exam sheets (`validation/exam/`, 815 questions; 51 files excluded where the answer could not be cleanly separated — mostly multi-part coding answers). 65 exam sessions were then sat by Claude Sonnet agents role-playing a 3rd-year CS student with solid-but-imperfect knowledge of the studied d2l.ai chapter. Each student answered every question, rated its clarity (1–5), and flagged anything confusing. Independent grader agents scored each answer against the official keys and diagnosed every non-correct answer as *student error*, *ambiguous question*, *debatable key*, or *missing context*; justified clarity complaints on otherwise-correct answers were flagged as *unclear wording* / *too demanding*. Per-question details: `validation/student-reports/*.json`.

## Headline results

| Metric | Value |
|---|---|
| Questions attempted | 814 |
| Correct | 706 (87%) |
| Partially correct | 102 (13%) |
| Incorrect | 6 |
| Average clarity rating | 4.7 / 5 |
| Questions where the student raised an issue | 327 (40%) |

Diagnosis of the 108 non-correct answers:

| Diagnosis | Count | Meaning |
|---|---|---|
| student_error | 54 | fair question, student simply got it wrong — the desired outcome |
| debatable_key | 23 | student's answer is defensible; official key arguably wrong or not uniquely correct |
| missing_context | 23 | unanswerable without material the student could not have |
| ambiguous_question | 17 | wording admits multiple readings |
| too_demanding | 11 | scope/time far beyond the chapter |

**Interpretation:** the tests are largely answerable and understandable (86% score, clarity 4.7). But exactly half of all misses (54/108) were the student's fault; the other half point at the questions themselves — those are listed below and are the actionable output of this experiment.

## Results by topic

| Topic [variant] | N | Correct | Partial | Incorrect | Clarity | Flags |
|---|---|---|---|---|---|---|
| 01-preliminaries--01-index [pro] | 15 | 14 | 1 | 0 | 4.9 | 4 |
| 01-preliminaries--02-ndarray [free] | 17 | 14 | 3 | 0 | 4.9 | 3 |
| 01-preliminaries--02-ndarray [pro] | 8 | 8 | 0 | 0 | 4.8 | 3 |
| 01-preliminaries--03-pandas [free] | 10 | 9 | 1 | 0 | 4.9 | 2 |
| 01-preliminaries--03-pandas [pro] | 14 | 11 | 3 | 0 | 4.9 | 5 |
| 01-preliminaries--04-linear-algebra [free] | 11 | 11 | 0 | 0 | 5.3 | 3 |
| 01-preliminaries--04-linear-algebra [pro] | 17 | 14 | 3 | 0 | 4.7 | 3 |
| 01-preliminaries--05-calculus [free] | 10 | 10 | 0 | 0 | 4.9 | 4 |
| 01-preliminaries--05-calculus [pro] | 15 | 15 | 0 | 0 | 4.9 | 2 |
| 01-preliminaries--06-autograd [free] | 15 | 15 | 0 | 0 | 4.5 | 7 |
| 01-preliminaries--06-autograd [pro] | 12 | 10 | 2 | 0 | 4.5 | 3 |
| 01-preliminaries--07-probability [free] | 15 | 12 | 3 | 0 | 4.7 | 5 |
| 01-preliminaries--07-probability [pro] | 16 | 16 | 0 | 0 | 5.0 | 5 |
| 01-preliminaries--08-lookup-api [free] | 10 | 10 | 0 | 0 | 4.6 | 3 |
| 01-preliminaries--08-lookup-api [pro] | 14 | 13 | 1 | 0 | 4.6 | 6 |
| 02-linreg--01-linear-regression [free] | 14 | 13 | 1 | 0 | 4.9 | 2 |
| 02-linreg--01-linear-regression [pro] | 29 | 27 | 2 | 0 | 4.6 | 12 |
| 02-linreg--05-linear-regression-concise [free] | 15 | 12 | 3 | 0 | 4.7 | 7 |
| 02-linreg--05-linear-regression-concise [pro] | 10 | 8 | 2 | 0 | 4.7 | 3 |
| 02-linreg--06-generalization [free] | 25 | 22 | 3 | 0 | 4.8 | 4 |
| 02-linreg--06-generalization [pro] | 25 | 19 | 5 | 1 | 4.8 | 7 |
| 02-linreg--07-weight-decay [free] | 10 | 6 | 4 | 0 | 3.5 | 6 |
| 02-linreg--07-weight-decay [pro] | 14 | 12 | 2 | 0 | 4.8 | 4 |
| 03-linclass--01-softmax-regression [free] | 14 | 14 | 0 | 0 | 4.9 | 2 |
| 03-linclass--01-softmax-regression [pro] | 16 | 14 | 2 | 0 | 4.6 | 4 |
| 03-linclass--05-softmax-regression-concise [free] | 15 | 12 | 3 | 0 | 4.9 | 3 |
| 03-linclass--05-softmax-regression-concise [pro] | 16 | 16 | 0 | 0 | 4.6 | 6 |
| 03-linclass--06-generalization-classification [free] | 16 | 15 | 1 | 0 | 4.9 | 3 |
| 03-linclass--06-generalization-classification [pro] | 20 | 19 | 1 | 0 | 4.9 | 1 |
| 03-linclass--07-environment-and-distribution-shift [free] | 25 | 23 | 2 | 0 | 4.8 | 5 |
| 03-linclass--07-environment-and-distribution-shift [pro] | 7 | 6 | 1 | 0 | 4.4 | 3 |
| 04-mlp--01-mlp [free] | 21 | 19 | 2 | 0 | 4.5 | 5 |
| 04-mlp--01-mlp [pro] | 26 | 24 | 2 | 0 | 4.9 | 6 |
| 04-mlp--02-mlp-implementation [free] | 10 | 9 | 1 | 0 | 4.9 | 4 |
| 04-mlp--02-mlp-implementation [pro] | 10 | 8 | 2 | 0 | 4.7 | 4 |
| 04-mlp--03-backprop [free] | 10 | 10 | 0 | 0 | 4.7 | 3 |
| 04-mlp--03-backprop [pro] | 26 | 18 | 8 | 0 | 4.4 | 8 |
| 04-mlp--04-numerical-stability-and-init [free] | 9 | 6 | 3 | 0 | 4.7 | 4 |
| 04-mlp--04-numerical-stability-and-init [pro] | 10 | 10 | 0 | 0 | 4.8 | 3 |
| 04-mlp--05-generalization-deep [free] | 11 | 10 | 1 | 0 | 5.0 | 2 |
| 04-mlp--05-generalization-deep [pro] | 10 | 8 | 2 | 0 | 4.9 | 3 |
| 04-mlp--06-dropout [free] | 12 | 10 | 2 | 0 | 4.4 | 3 |
| 04-mlp--06-dropout [pro] | 14 | 13 | 0 | 1 | 4.7 | 4 |
| 04-mlp--07-kaggle-house-price [free] | 12 | 11 | 1 | 0 | 4.8 | 1 |
| 04-mlp--07-kaggle-house-price [pro] | 15 | 13 | 2 | 0 | 4.9 | 5 |
| 05-builders--00-all [pro] | 77 | 55 | 19 | 3 | 4.4 | 33 |
| 05-builders--01-model-construction [free] | 11 | 8 | 3 | 0 | 4.6 | 3 |
| 05-builders--02-parameters [free] | 10 | 9 | 1 | 0 | 4.5 | 3 |
| 05-builders--03-init-param [free] | 10 | 10 | 0 | 0 | 4.7 | 5 |
| 05-builders--04-lazy-init [free] | 9 | 7 | 2 | 0 | 4.2 | 6 |
| 05-builders--05-custom-layer [free] | 9 | 9 | 0 | 0 | 4.8 | 3 |
| 05-builders--06-read-write [free] | 10 | 8 | 2 | 0 | 4.6 | 4 |
| 05-builders--07-use-gpu [free] | 12 | 11 | 0 | 1 | 4.9 | 4 |

## Flagged questions (actionable)

### Debatable or wrong answer keys — fix the key or accept alternatives (24)

- `01-preliminaries--03-pandas/pro/question_08_medium_application.md` — Dataset C: key says deletion/dummy_na=False; student chose dummy_na=True, a defensible alternative.
- `01-preliminaries--04-linear-algebra/free/question_04_application_medium.md` — Student computed 6,422,528 (32×784×256) which is arithmetically correct; official key states 6,291,456, an error.
- `01-preliminaries--05-calculus/free/question_07_application.md` — Key rounds sigma(1.4) to 0.802 giving 0.000636; true value is ~0.000693, closer to student's 0.000699.
- `01-preliminaries--07-probability/free/question_06_application.md` — Official E[E]=0.06 is an arithmetic error; correct sum of terms is 0.02, matching student.
- `01-preliminaries--07-probability/free/question_09_application.md` — Key's 2500 for part 3 is an unexplained conservative rounding; student's mathematical answer of 1275 is correct.
- `01-preliminaries--07-probability/pro/question_11_application.md` — Joint probability table sums to 1.31 not 1.0; key falsely asserts sum=1.00.
- `01-preliminaries--07-probability/pro/question_16_coding.md` — BUG1 (>0.5 on 0/1 floats) and BUG9 (ylim 0-1 for probability) are not genuine bugs.
- `02-linreg--01-linear-regression/free/question_06_application.md` — Key ranks pure SGD above full batch; student reversed them — both orderings are defensible depending on context.
- `02-linreg--06-generalization/free/question_08_synthesis.md` — Approach 3 recommendation is defensible given the 'robust performance estimates' constraint; key prefers Approach 1.
- `02-linreg--06-generalization/pro/question_05_application.md` — Both B and C are factually correct; the key's preference for C over B is arguable since B is also an accurate overall assessment.
- `02-linreg--06-generalization/pro/question_08_application.md` — Key ranks weight decay above early stopping; student reversed them. Both orderings are defensible depending on context.
- `02-linreg--06-generalization/pro/question_13_synthesis_regularization_evaluation.md` — Ranking B (dropout+early stopping) above A (more data) is pragmatically defensible; key's A>B prioritizes theory.
- `03-linclass--05-softmax-regression-concise/pro/question_06_application.md` — BFLOAT16 hardware support is limited on real mobile chips; INT8 is more common in practice.
- `03-linclass--07-environment-and-distribution-shift/pro/question_10.md` — Official key answer [0.25,0.39,0.36] is numerically wrong; student's [0.375,0.25,0.375] correctly solves the row-stochastic system.
- `04-mlp--02-mlp-implementation/free/question_02_foundational.md` — Key requires `max`; `torch.maximum` is the modern PyTorch API for element-wise max and is functionally identical for ReLU.
- `04-mlp--05-generalization-deep/free/question_06_medium.md` — Key says classical theory best at 900-1500 neurons (peak), student says 50-800; both are arguable but key is standard.
- `04-mlp--05-generalization-deep/pro/question_05_application.md` — Key recommends patience=3-5; student used 20, which is defensible since validation data is reported every 10 epochs.
- `04-mlp--05-generalization-deep/pro/question_07_application.md` — Dropout for Scenario A and L1 for Scenario C are defensible; key prefers weight decay and dropout respectively.
- `04-mlp--06-dropout/free/question_09_synthesis.md` — Part B demands a 'novel' variant but the key's own answer and student's answer both describe existing published techniques.
- `04-mlp--06-dropout/pro/question_06_application_architecture_config.md` — Student chose C (FC-only dropout); official key is B. Embedding/LSTM dropout is genuinely optional in practice.
- `05-builders--00-all/pro/lazy_init_question_05.md` — Key prefers real-data forward pass; student prefers dummy pass — both equally valid.
- `05-builders--00-all/pro/use_gpu_question_07.md` — Batch size vs gradient accumulation ranking for memory savings is genuinely debatable.
- `05-builders--00-all/pro/use_gpu_question_10.md` — Student's tensor parallelism hybrid is equally valid as key's pipeline parallelism hybrid for 10B model.
- `01-preliminaries--01-index/pro/application_11_documentation_api.md` — Key ranks tutorials above API reference; putting API reference first is equally defensible for proficient developers.

### Ambiguous wording — reword so only one reading exists (50)

- `01-preliminaries--02-ndarray/pro/question_06_application.md` — Question implies (3,) directly broadcasts over (3,224,224), but right-alignment requires explicit reshape to (3,1,1).
- `01-preliminaries--02-ndarray/pro/question_09_application.md` — Phrasing 'identify which will work' implies some fail, but all three scenarios are valid broadcasts.
- `01-preliminaries--03-pandas/free/question_10_coding.md` — Part B shape depends on whether dummy_na fix (Mistake 1) is accepted, creating an unacknowledged dependency between parts.
- `01-preliminaries--04-linear-algebra/free/question_05_application_medium.md` — Sub-task 1 phrasing 'average daily temperature' genuinely admits both (5,) scalar-per-city and (5,30) per-day readings.
- `01-preliminaries--04-linear-algebra/pro/question_13_architecture_design.md` — Question says '3 hidden layers' but asks for W1–W4; it is unclear whether W4 is a hidden or output layer.
- `01-preliminaries--05-calculus/pro/question_10.md` — Question mixes 1/n average loss formula with single-sample scenario; n=1 vs mean convention is genuinely unclear.
- `01-preliminaries--06-autograd/free/question_03_foundational.md` — Compound true/false with two sub-claims; unclear whether a single T/F word or split explanation is expected.
- `01-preliminaries--06-autograd/free/question_12_synthesis.md` — Part D is a research-opinion prompt far outside the autograd chapter's preliminary scope.
- `01-preliminaries--07-probability/pro/question_14_synthesis.md` — Part C provides only correlation 0.4, insufficient for exact joint distribution recalculation.
- `01-preliminaries--08-lookup-api/pro/question_08_application.md` — Question does not restrict to built-in tools for goal C, unlike Q10, creating scope ambiguity.
- `01-preliminaries--08-lookup-api/pro/question_13_synthesis.md` — Chapter barely covers documentation philosophy; cross-framework synthesis requires external knowledge.
- `02-linreg--01-linear-regression/pro/question_04_squared_error_loss.md` — Both B and C are valid squared-error formulas; 1/2 factor is convention, not definition.
- `02-linreg--01-linear-regression/pro/question_28_debugging_code.md` — Bugs are pre-labeled as '# Bug 1:', '# Bug 2:' in the code comments, undermining the debugging exercise.
- `02-linreg--05-linear-regression-concise/free/question_05_application.md` — Question asks about 'the implementation' without clarifying whether LazyLinear (d2l code) or standard nn.Linear is expected.
- `02-linreg--05-linear-regression-concise/free/question_09_application.md` — No explicit hint to use LazyLinear; student's nn.Linear(4,1) answer is natural and functionally correct.
- `02-linreg--07-weight-decay/free/question_17_synthesis.md` — Embedded 'Sample Complete Answer' in question body is ambiguous about what student should produce.
- `02-linreg--07-weight-decay/pro/question_12_synthesis.md` — Company A's 23% false positive rate is primarily a class-imbalance/threshold issue, not directly a weight decay issue.
- `03-linclass--01-softmax-regression/free/question_03_foundational.md` — Two blanks in the formula overlap in meaning; the third blank describes the same term as the second.
- `03-linclass--01-softmax-regression/pro/question_02_one_hot_encoding.md` — Question does not specify category ordering; any consistent encoding is valid per key itself.
- `03-linclass--01-softmax-regression/pro/question_06_softmax_calculations.md` — 'Class 2 (middle class)' mixes 1-indexed and positional language; indexing convention is unclear.
- `03-linclass--05-softmax-regression-concise/free/question_12.md` — Part D asks LogSumExp benefits 'beyond numerical stability' without specifying expected scope; multiple valid interpretations.
- `03-linclass--05-softmax-regression-concise/pro/question_03_foundational.md` — Answer key visibly embedded in question file, making it self-spoiling fill-in-the-blank.
- `03-linclass--06-generalization-classification/free/question_08_application.md` — Question says 'any feature' for depth-1 trees; VC dimension in d dimensions vs 1D is genuinely ambiguous.
- `03-linclass--06-generalization-classification/pro/question_09_application.md` — Part C says '4 different models' but means 4 samples for one model; ambiguity made the student's answer only partially correct.
- `03-linclass--07-environment-and-distribution-shift/free/question_12_medium.md` — Confusion matrix orientation convention not stated; numerical inversion required but no calculator provided.
- `03-linclass--07-environment-and-distribution-shift/free/question_18_medium.md` — Causal direction for plant disease and speech emotion is genuinely debatable without additional domain context.
- `03-linclass--07-environment-and-distribution-shift/pro/question_05.md` — Answer options were stripped from the exam sheet, forcing student to reconstruct choices without seeing them.
- `04-mlp--01-mlp/free/question_02_foundational.md` — Word bank contains both 'linear' and 'affine'; key requires 'affine' twice but the distinction is not enforced by the options.
- `04-mlp--01-mlp/free/question_12_application.md` — Question 'assume 50% active' is ambiguous: effective multiplier 0.5 vs gradient=1 per active path yield different numbers.
- `04-mlp--01-mlp/pro/question_03_foundational.md` — Monotonicity claim is per-feature; multi-feature linear models can be non-monotonic globally.
- `04-mlp--01-mlp/pro/question_14_application.md` — Option B uses only ~62k of ~100k budget, making the fixed-budget framing misleading.
- `04-mlp--01-mlp/pro/question_26_coding.md` — 'Show statistical significance' is vague; 3 seeds is insufficient for a proper significance test.
- `04-mlp--02-mlp-implementation/free/question_04_application.md` — Asks for alternative 'more efficient' than 512, but 512 is already 2^9 and optimal; premise is self-contradictory.
- `04-mlp--02-mlp-implementation/pro/question_10_coding.md` — Code comments pre-label Bug 1/2/3, making identification of Bug 4 ambiguous between std and bias.
- `04-mlp--03-backprop/pro/coding_q02.md` — Whether to normalize dW/db by batch_size depends on loss reduction mode, not specified explicitly.
- `04-mlp--07-kaggle-house-price/pro/question_10_coding_medium.md` — Primary structural bug (concatenate before preprocessing) is easy to miss; question framing suggests debugging not redesign.
- `04-mlp--07-kaggle-house-price/pro/question_12_coding_hard.md` — Asymmetric loss formulation (squared vs absolute error) is not specified; multiple defensible implementations exist.
- `05-builders--00-all/pro/custom_layer_question_09.md` — "1x1, 3x3, 5x5 scales" is convolutional notation, ambiguous in an attention-layer design context.
- `05-builders--00-all/pro/init_param_question_10.md` — Official solution is fully embedded in the question body, making it not a genuine exam question.
- `05-builders--00-all/pro/parameters_question_08.md` — 'Adaptive parameter sharing' and 'dynamic control over sharing patterns' are not defined; reads more like a research design prompt.
- `05-builders--00-all/pro/read_write_questions.md` — Index/summary file included as a gradeable question; no actual question to answer.
- `05-builders--01-model-construction/free/question_06_application.md` — Many open-ended blanks with no unique correct answer; key explicitly lists multiple valid alternatives.
- `05-builders--01-model-construction/free/question_10_coding_implementation.md` — LazyLinear requirement is misleading for a conv-based ResNet; parameter-sharing requirement vague in this context.
- `05-builders--03-init-param/free/question_03_foundational.md` — Blank 2 ('constant value') is genuinely ambiguous; key itself says 'constant (or specific value like 1)'.
- `05-builders--04-lazy-init/free/question_06_application.md` — 'Different resolutions without redefining the network' is misleading; FC weights differ per resolution so one checkpoint cannot serve all sizes.
- `05-builders--05-custom-layer/free/question_08_hard.md` — Variable-input requirement conflicts with fixed nn.Parameter size; temperature learnable vs fixed is unspecified.
- `05-builders--06-read-write/free/question_02_foundational_easy.md` — Does not specify recommended approach; torch.save(model,...) technically saves both architecture and params.
- `05-builders--06-read-write/free/question_10_coding_exercise.md` — Bug 2 labels torch.save(model,...) as a bug; it works — it is a best-practice violation, not an error.
- `05-builders--07-use-gpu/free/question_02_foundational.md` — Student was unsure about JAX/TF defaults; the question wording could imply partial truth about TF2 eager mode.
- `01-preliminaries--01-index/pro/synthesis_13_framework_analysis.md` — Abstract Framework X/Y labels are ungrounded; students may map them to different real frameworks, skewing analysis.

### Missing context — add the needed information to the stem or drop (34)

- `01-preliminaries--02-ndarray/pro/question_08_application.md` — Parts 3-4 ask about JAX and TensorFlow, which are outside the d2l ndarray chapter scope.
- `01-preliminaries--04-linear-algebra/free/question_11_coding_hard.md` — multi_head_attention signature omits W_Q/W_K/W_V/W_O weight matrices; key itself acknowledges the projection is absent.
- `01-preliminaries--08-lookup-api/free/question_08_application.md` — Expects recall of specific dir() outputs across 4 frameworks without a live Python environment.
- `01-preliminaries--08-lookup-api/pro/question_10_application.md` — JAX default dtype (float64 vs float32) cannot be confirmed without a live Python session.
- `02-linreg--06-generalization/pro/question_08_application_kfold_cv.md` — Student believed file was incomplete; actual file has all three sub-questions. Student's improvised answer was nonetheless substantively correct.
- `02-linreg--06-generalization/pro/question_09_application_dataset_size_impact.md` — Student believed file was incomplete; actual file has three sub-questions. Student's improvised answer partially incorrect on Scenario A.
- `02-linreg--07-weight-decay/free/question_08_application.md` — Student's exam copy lacked the three explicit sub-questions (Parts A/B/C); answer is understandably incomplete.
- `02-linreg--07-weight-decay/free/question_09_application.md` — Student's exam copy lacked the three explicit sub-questions (Parts A/B/C); answer is understandably incomplete.
- `02-linreg--07-weight-decay/free/question_10_application.md` — Student's exam copy lacked the three explicit sub-questions (Parts A/B/C); answer is understandably incomplete.
- `03-linclass--01-softmax-regression/pro/question_13_information_theory_integration.md` — Requires PAC learning, Kolmogorov complexity, information bottleneck — far beyond softmax regression chapter scope.
- `03-linclass--05-softmax-regression-concise/free/question_03.md` — Exact textbook bound [-90,90] is hard to recall; student's concern about precision is justified for a fill-in-blank.
- `03-linclass--07-environment-and-distribution-shift/free/question_21_hard.md` — Meta-learning (MAML) not covered in d2l chapter 3.7; question requires advanced ML knowledge beyond course scope.
- `03-linclass--07-environment-and-distribution-shift/free/question_22_hard.md` — Causal inference, do-calculus, IV methods not in d2l chapter 3.7; question requires causal ML knowledge beyond course scope.
- `04-mlp--01-mlp/free/question_21_coding.md` — 50% speedup target is environment-dependent; hardware, batch size, and GPU availability unspecified.
- `04-mlp--01-mlp/pro/question_24_synthesis.md` — Requires knowledge of MLP-Mixer, KAN, Transformers not covered in d2l chapter 4.1.
- `04-mlp--02-mlp-implementation/pro/question_07_application.md` — JAX/Flax and MXNet not covered in the MLP implementation chapter; student lacked study material.
- `04-mlp--03-backprop/free/question_10_coding.md` — Expected solution is embedded in the same file students receive, undermining exam validity.
- `04-mlp--03-backprop/pro/application_q02.md` — W_output values never provided; hidden-layer gradients cannot be computed numerically. Complaint justified.
- `04-mlp--03-backprop/pro/synthesis_q03.md` — Design-a-novel-algorithm question goes far beyond backprop chapter; no unique correct answer exists.
- `04-mlp--03-backprop/pro/synthesis_q04.md` — Distributed training communication analysis requires systems ML knowledge outside backprop chapter scope.
- `04-mlp--04-numerical-stability-and-init/free/question_07_application.md` — CNN-specific case study in an MLP/init chapter; BN and CNN dynamics not covered in the d2l section.
- `04-mlp--06-dropout/free/question_10_synthesis.md` — Sub-questions (4 parts) were stripped with the answer key; student could not answer what they could not see.
- `05-builders--00-all/pro/custom_layer_question_04.md` — Exam sheet apparently omitted answer choices A-D; student inferred correctly but lacked full context.
- `05-builders--00-all/pro/custom_layer_questions.md` — Combined sheet; only Question 1 was visible to the student, rest of questions not shown.
- `05-builders--00-all/pro/init_param_questions.md` — Overview/index file, not a standalone question; no clear task for student.
- `05-builders--00-all/pro/lazy_init_questions.md` — Overview/index file, not a standalone question.
- `05-builders--00-all/pro/model_construction_question_01.md` — Student's copy lacked answer choices; student answered conceptually correctly but couldn't select option.
- `05-builders--00-all/pro/model_construction_question_10.md` — Complete reference solution embedded in the exam file, making it unanswerable as a blind coding exercise.
- `05-builders--00-all/pro/use_gpu_question_09.md` — Question doesn't state Adam optimizer is used, making optimizer-state memory analysis slightly under-specified.
- `05-builders--00-all/pro/use_gpu_questions.md` — Compilation meta-document inadvertently assigned as standalone exam item; student cannot answer uniquely.
- `05-builders--04-lazy-init/free/question_09_synthesis.md` — Requires FSDP/DeepSpeed distributed-systems knowledge that the d2l lazy-init chapter does not cover.
- `05-builders--05-custom-layer/free/question_07_medium.md` — Requires TensorFlow knowledge not covered in the d2l custom-layer section; student answered correctly despite this gap.
- `05-builders--06-read-write/free/question_09_synthesis_hard.md` — Asks for chapter examples from JAX and MXNet but the assigned section barely covers those frameworks.
- `01-preliminaries--01-index/pro/foundational_03_calculus_concepts.md` — Official answer key printed in the question sheet, making this a transparency problem rather than a real test.

### Scope/time beyond the chapter — retarget, split, or move to a later chapter (95)

- `01-preliminaries--02-ndarray/free/question_14_synthesis.md` — Requires MLOps/edge-deployment knowledge far outside the ndarray preliminaries chapter scope.
- `01-preliminaries--02-ndarray/free/question_15_synthesis.md` — Requires transformer internals and CUDA kernel knowledge not covered in ndarray preliminaries.
- `01-preliminaries--03-pandas/free/question_08_hard.md` — Open-ended essay with 4 sub-points; multiple valid topic choices make consistent grading difficult.
- `01-preliminaries--03-pandas/pro/question_11_hard_synthesis.md` — Requires Kalman filters and real-time sensor fusion far beyond the pandas tutorial scope.
- `01-preliminaries--03-pandas/pro/question_12_hard_synthesis.md` — Requires MLOps tooling knowledge (Feast, dbt, model registries) well beyond tutorial material.
- `01-preliminaries--03-pandas/pro/question_14_coding_hard.md` — Full production class with reverse encoding in 12 min is unreasonable for a tutorial-level exam.
- `01-preliminaries--04-linear-algebra/pro/question_14_transformation_analysis.md` — Six sub-parts spanning geometry, eigenvalues, gradient flow, and regularization exceeds chapter-exercise scope.
- `01-preliminaries--04-linear-algebra/pro/question_15_numerical_stability.md` — Five sub-parts including SVD-level conditioning and matrix factorization design; 18-min estimate is insufficient.
- `01-preliminaries--05-calculus/free/question_09_synthesis.md` — Four-part deep essay with 20-minute estimate is tight for thorough coverage of backprop analysis.
- `01-preliminaries--05-calculus/free/question_10_synthesis.md` — Five-part critical analysis essay with 25-minute limit is unrealistic for comprehensive answers.
- `01-preliminaries--05-calculus/pro/question_14.md` — Requires focal loss, adaptive clipping schedules, and OneCycleLR — concepts well beyond the d2l.ai calculus chapter.
- `01-preliminaries--06-autograd/free/question_11_synthesis.md` — Open-ended design essay with no rubric or depth guidance; hard to scope within 15-20 minutes.
- `01-preliminaries--06-autograd/free/question_13_synthesis.md` — Four multi-part sections totalling 25 minutes; heavily overlaps Q11 and Q12 content.
- `01-preliminaries--06-autograd/free/question_15_coding_advanced.md` — Covers gradient checkpointing, QAT, Gumbel-Softmax, and second-order optimization — well beyond chapter scope.
- `01-preliminaries--06-autograd/pro/question_10_synthesis_autograd_tradeoffs.md` — Essay demands forward-mode AD and gradient checkpointing depth beyond the d2l autograd chapter scope.
- `01-preliminaries--06-autograd/pro/question_11_synthesis_framework_integration.md` — Multi-framework integration design requires JAX/TF internals and DLPack knowledge well beyond the chapter.
- `01-preliminaries--06-autograd/pro/question_12_coding_practical_implementation.md` — Part C (gradient checkpointing, mixed precision) is beyond the d2l autograd chapter scope.
- `01-preliminaries--07-probability/free/question_12_synthesis.md` — Four-part essay in 15 minutes is tight; student complaint about depth/time is justified.
- `01-preliminaries--07-probability/free/question_14_synthesis.md` — Graduate-seminar critical analysis of cutting-edge DL research is beyond an intro probability chapter.
- `01-preliminaries--07-probability/pro/question_12_synthesis.md` — Requires MC Dropout and Bayesian deep learning beyond d2l probability chapter scope.
- `01-preliminaries--07-probability/pro/question_13_synthesis.md` — Requires Markowitz covariance portfolio formula beyond d2l probability chapter scope.
- `01-preliminaries--08-lookup-api/free/question_09_synthesis.md` — Parts 3-4 are broad opinion/reflection essays misaligned with a lookup-api unit scope.
- `01-preliminaries--08-lookup-api/free/question_10_synthesis.md` — Framework migration tool design question far exceeds basic API-lookup learning objectives.
- `01-preliminaries--08-lookup-api/pro/question_12_synthesis.md` — Full essay strategy design goes well beyond brief chapter section on lookup-api.
- `01-preliminaries--08-lookup-api/pro/question_14_synthesis.md` — Speculative quantum-classical tool design is open-ended with no chapter grounding.
- `02-linreg--01-linear-regression/free/question_11_synthesis.md` — Three-part synthesis with 12-min limit; parts A/B/C overlap heavily, justified complaint.
- `02-linreg--01-linear-regression/pro/question_17_business_application.md` — Four broad essay sub-tasks in 8 minutes; tests general ML knowledge beyond d2l chapter scope.
- `02-linreg--01-linear-regression/pro/question_22_neural_network_foundation.md` — Part C asks about dropout and batch normalization connections, which are not covered in the d2l linear regression chapter.
- `02-linreg--01-linear-regression/pro/question_23_optimization_tradeoffs.md` — Formal O-notation convergence rates and Robbins-Monro conditions go beyond the d2l linear regression chapter scope.
- `02-linreg--01-linear-regression/pro/question_24_ml_system_design.md` — Full production MLOps system design (Kafka, Kubernetes, feature stores) is far beyond a foundational linear regression chapter.
- `02-linreg--01-linear-regression/pro/question_25_theoretical_analysis.md` — Durbin-Watson and Breusch-Pagan tests and Gauss-Markov theorem details are statistics-course material, not d2l chapter content.
- `02-linreg--01-linear-regression/pro/question_26_mathematical_foundations.md` — Bayesian prior derivations, sampling distributions of estimators, and condition number analysis go well beyond the chapter.
- `02-linreg--01-linear-regression/pro/question_29_advanced_optimization.md` — 25-minute full ML framework implementation with production-ready code is excessive for a single exam question.
- `02-linreg--05-linear-regression-concise/free/question_11_synthesis_analysis.md` — Requires equal familiarity with all four frameworks; MXNet is largely deprecated, making balanced comparison unrealistic.
- `02-linreg--05-linear-regression-concise/free/question_12_synthesis_analysis.md` — Theoretical convergence derivation (spectral analysis of Hessian) goes beyond scope of concise API section.
- `02-linreg--05-linear-regression-concise/free/question_13_synthesis_analysis.md` — Five sub-parts with MXNet comparison; broad essay scope without word limit; MXNet deprecation makes comparison outdated.
- `02-linreg--05-linear-regression-concise/free/question_15_coding.md` — Requires full working code for four advanced features plus a custom DataModule; 25-30 min for an exam question is excessive.
- `02-linreg--05-linear-regression-concise/pro/question_08_synthesis.md` — 8-point Part A demands full system design far beyond the d2l concise linear regression chapter scope.
- `02-linreg--05-linear-regression-concise/pro/question_09_synthesis.md` — 25-minute paper-review essay with straw-man claims exceeds chapter scope; student complaint is justified.
- `02-linreg--06-generalization/free/question_12_synthesis.md` — 4-part AV case study with trade-off analysis and roadmap genuinely exceeds a 15-minute exam slot.
- `02-linreg--06-generalization/pro/question_12_synthesis_complexity_tradeoffs.md` — 15-minute estimate for three fully justified real-world analyses is unrealistically tight.
- `02-linreg--06-generalization/pro/question_14_synthesis_theory_vs_practice.md` — Requires domain adaptation and causal inference knowledge beyond d2l.ai generalization chapter scope.
- `02-linreg--07-weight-decay/free/question_17_synthesis.md` — Research-level DPN design problem is far beyond d2l section 02-07 weight-decay scope.
- `02-linreg--07-weight-decay/pro/question_10_synthesis.md` — 5 sub-parts with domain-shift and medical AI design; well beyond weight decay chapter scope for 15 minutes.
- `02-linreg--07-weight-decay/pro/question_11_synthesis.md` — Requires NTK theory, lottery ticket hypothesis, and PAC-Bayes; far beyond d2l chapter 3.7 material.
- `02-linreg--07-weight-decay/pro/question_14_coding.md` — Full runnable adaptive optimizer + monitor + training loop in 15 minutes is homework-scale, not exam-scale.
- `03-linclass--01-softmax-regression/free/question_09_synthesis.md` — Part A requires formal convexity proof (Hessian PSD analysis) beyond d2l Chapter 4.1 coverage.
- `03-linclass--01-softmax-regression/pro/question_14_computational_scaling.md` — Asks for senior systems engineering (1M QPS serving, cost estimation) in 18 min; well beyond chapter scope.
- `03-linclass--05-softmax-regression-concise/free/question_13.md` — Requires enterprise NLP system design across 15 languages; far exceeds the chapter's concise softmax scope.
- `03-linclass--05-softmax-regression-concise/pro/question_12_synthesis.md` — 300-400 word essay with 5 sub-points and future-trends speculation exceeds typical exam scope.
- `03-linclass--05-softmax-regression-concise/pro/question_13_synthesis.md` — API design with backward compatibility is a software-engineering exercise beyond d2l section content.
- `03-linclass--05-softmax-regression-concise/pro/question_14_synthesis.md` — Requires industry systems knowledge (two-tower, TensorRT, sampled softmax) far beyond the section.
- `03-linclass--05-softmax-regression-concise/pro/question_16_coding.md` — Part C (hierarchical/sampled softmax for 50k classes) goes well beyond the concise-implementation section.
- `03-linclass--06-generalization-classification/free/question_14_coding.md` — Full PyTorch CIFAR-10 implementation in 25 minutes is very tight; description-only answer accepted.
- `03-linclass--06-generalization-classification/free/question_11_synthesis.md` — Open-ended 5-part MLOps design in 15 minutes; expected depth is unclear for an exam setting.
- `03-linclass--07-environment-and-distribution-shift/free/question_23_hard.md` — CUSUM, Chow test, PELT from econometrics/time-series literature not covered in d2l distribution shift chapter.
- `03-linclass--07-environment-and-distribution-shift/pro/question_20.md` — 25-minute open-ended research-design question is unusually broad for a single exam item.
- `04-mlp--01-mlp/free/question_17_synthesis.md` — 500-700 word essay in an exam context is excessive for a single question; student concern is justified.
- `04-mlp--01-mlp/pro/question_21_synthesis.md` — 500-700 word essay is unusually long for a 15-min exam question; student complaint justified.
- `04-mlp--01-mlp/pro/question_23_synthesis.md` — Open-ended research design question; predicting a 'mathematical relationship' may invite a null result by design.
- `04-mlp--02-mlp-implementation/free/question_08_synthesis.md` — Requires knowledge of CNNs, mobile deployment, and ResNets not yet introduced at this chapter.
- `04-mlp--02-mlp-implementation/free/question_09_synthesis.md` — Part C's computational-complexity-class framing (NP-hard, NAS) is loosely connected to chapter content.
- `04-mlp--02-mlp-implementation/pro/question_08_synthesis.md` — 400-600 word essay in exam extends well beyond chapter scope into CNNs and deployment systems.
- `04-mlp--02-mlp-implementation/pro/question_09_synthesis.md` — 25-minute multi-part scenario with hardware specifics (RTX 3080) exceeds chapter scope.
- `04-mlp--03-backprop/free/question_08_hard.md` — 4 research-level sub-parts in 20 min; question also contains garbled shared-weight notation (Wₜʰᵃʳᵉᵈᵈᵉᵒᵉ).
- `04-mlp--03-backprop/free/question_09_hard.md` — 5 sub-parts including future AD predictions in 25 min; exceeds reasonable course-exam scope.
- `04-mlp--03-backprop/pro/application_q07.md` — 4-minute time estimate for full Adam matrix arithmetic is tight; bias correction nuance for v easily missed.
- `04-mlp--03-backprop/pro/coding_q03.md` — Hard open-ended design requiring PyTorch-specific API knowledge beyond core backprop theory scope.
- `04-mlp--03-backprop/pro/synthesis_q05.md` — Full medical AI architecture design (EWC, GradNorm, quantization) unreasonable for a backprop chapter exam in 20 min.
- `04-mlp--04-numerical-stability-and-init/free/question_06_application.md` — 15 points across 3 networks in 7 min; student complaint about insufficient depth per sub-point is justified.
- `04-mlp--04-numerical-stability-and-init/free/question_08_synthesis.md` — 25-point design + mathematical proof in 15 min is excessive for the section scope.
- `04-mlp--04-numerical-stability-and-init/free/question_09_synthesis.md` — 25-point graduate-level peer review in 20 min; mathematical counter-experiment proof unreasonably demanding.
- `04-mlp--04-numerical-stability-and-init/pro/question_09_critical_analysis.md` — Five deep sub-questions in a 25-30 min window is unreasonably broad for timed exam conditions.
- `04-mlp--04-numerical-stability-and-init/pro/question_10_coding_exercise.md` — Three coding sub-parts (fix, monitor, compare) within 30-40 min is an unrealistic scope.
- `04-mlp--05-generalization-deep/free/question_10_hard.md` — 800-1000 word essay graded in exam context; depth criterion is hard to assess for open-ended synthesis.
- `04-mlp--05-generalization-deep/pro/question_09_synthesis.md` — Question requires continual learning, active learning, and deployment design well beyond the chapter's scope.
- `04-mlp--06-dropout/pro/question_11_synthesis_theoretical_analysis.md` — Full Tikhonov equivalence derivation and Part D depth exceed d2l dropout chapter coverage.
- `04-mlp--06-dropout/pro/question_12_synthesis_design_decision.md` — ViT architecture specifics and adaptive/learnable dropout not covered in d2l dropout chapter.
- `04-mlp--07-kaggle-house-price/free/question_13_coding.md` — Full class implementation in exam (40-45 min); reference solution has a real bug that misleads students.
- `04-mlp--07-kaggle-house-price/pro/question_07_synthesis.md` — Requires MLOps/production-system design knowledge explicitly outside the d2l MLP chapter scope.
- `04-mlp--07-kaggle-house-price/pro/question_13_coding_hard.md` — Full 6-method class implementation in 25 minutes is unrealistic for an exam setting without running code.
- `04-mlp--07-kaggle-house-price/pro/question_15_application.md` — 12 sub-answers across 3 scenarios in 12 minutes; scope far exceeds chapter content on domain adaptation.
- `05-builders--00-all/pro/model_construction_question_09.md` — Four advanced constraints (dynamic sizes, peak memory, checkpointing, multi-GPU) in 18 min is excessive for one exam question.
- `05-builders--00-all/pro/parameters_question_09.md` — 30-minute question requiring expert-level distributed training knowledge (ZeRO, FSDP) beyond 3rd-year course scope.
- `05-builders--00-all/pro/read_write_question_08.md` — Cross-framework PyTorch-to-TF exchange goes beyond the d2l read/write chapter scope.
- `05-builders--00-all/pro/read_write_question_09.md` — Production LLM I/O optimization is advanced MLOps, well beyond intro DL chapter level.
- `05-builders--00-all/pro/use_gpu_question_10.md` — Full three-strategy production-scale analysis in 15 minutes is very demanding; interconnect unspecified.
- `05-builders--01-model-construction/free/question_07_synthesis.md` — Cross-framework essay plus unified-abstraction design exceeds d2l chapter 05-01 scope; 15-min estimate unrealistic.
- `05-builders--02-parameters/free/question_11_synthesis_analysis.md` — 600-900 word structured essay with 4 full dimensions in 18 minutes is excessive for an exam setting.
- `05-builders--02-parameters/free/question_12_coding_exercise.md` — Three-part progressive coding exercise covering hooks, dynamic params, and lifecycle management in 25 minutes is project-scale.
- `05-builders--03-init-param/free/question_08_synthesis.md` — Requires batch-norm, residual, and attention knowledge beyond the init-param chapter scope.
- `05-builders--03-init-param/free/question_09_synthesis.md` — CNN-RNN-Attention hybrid design exceeds d2l init-param chapter; 12-minute estimate insufficient.
- `05-builders--03-init-param/free/question_10_coding.md` — Task 4 asks to 'run both methods and compare' — impractical in an exam without a runtime environment.
- `05-builders--04-lazy-init/free/question_08_synthesis.md` — 800-1200 word essay on a narrow chapter topic is disproportionate for a timed exam; student answer is substantively correct but abbreviated.
- `05-builders--05-custom-layer/free/question_09_hard.md` — Open-ended 5-dimension essay with no uniquely correct answer; 20-25 min scope is high for an exam question.

### Unclear wording (answer still gradable) — polish (43)

- `01-preliminaries--02-ndarray/free/question_02_foundational.md` — Item 4 blank asks for function name only; omitting shape args makes 'randn' look incomplete.
- `01-preliminaries--03-pandas/pro/question_13_coding_medium.md` — Key labels Error 1/2 in counter-intuitive order; student finds same bugs but in different sequence.
- `01-preliminaries--05-calculus/free/question_08_application.md` — Part A asks gradient of vector Ax; A^T is only correct under d2l.ai scalar-sum convention, not stated.
- `01-preliminaries--06-autograd/free/question_08_application.md` — Part C does not state whether students should derive the c/a relationship symbolically or just recognize it.
- `01-preliminaries--06-autograd/free/question_09_application.md` — Part A JAX section ambiguous: gradient of vector-to-vector function is not defined (Jacobian vs VJP).
- `01-preliminaries--07-probability/free/question_09_application.md` — Providing the true accuracy to compute error against is unusual; student's complaint is justified.
- `01-preliminaries--08-lookup-api/pro/question_03_foundational.md` — Fill-in-blank underscores are valid Python chars; placeholder format mildly ambiguous.
- `02-linreg--01-linear-regression/pro/question_02_linear_model_equation.md` — Key lists three equivalent forms, so blanks admit multiple valid answers without clear guidance.
- `02-linreg--01-linear-regression/pro/question_19_coefficient_interpretation.md` — Back-converting standardized coefficients to raw units requires multi-step arithmetic; student complaint is mildly justified.
- `02-linreg--01-linear-regression/pro/question_21_evaluation_metrics.md` — Weighted MSE listed as option with 'custom weights' label but question does not specify how to define those weights.
- `02-linreg--05-linear-regression-concise/free/question_02_foundational.md` — Fill-in-the-blank slots are awkward for a three-word phrase; ambiguous which API class name to write.
- `02-linreg--05-linear-regression-concise/pro/question_06_application.md` — Framework ranking for distributed training is subjective; student complaint about question breadth is partly justified.
- `02-linreg--06-generalization/free/question_07_application - 2.md` — Asking to rank Scenario D (50k+linear, likely underfitting) on an overfitting scale is genuinely ambiguous.
- `02-linreg--06-generalization/free/question_09_synthesis.md` — Part 3 scaling factor underspecified; student says 2x, key says 3-4x but acknowledges no exact rule.
- `02-linreg--07-weight-decay/free/question_02_foundational.md` — Question title says 'L2 norm' but asks for ‖w‖² (squared norm); option D is the actual L2 norm.
- `04-mlp--01-mlp/free/question_19_coding.md` — Task 3 asks to 'fix bugs in test code' but the test code has no actual bugs; complaint is justified.
- `04-mlp--03-backprop/pro/application_q04.md` — Batch size not stated; key also silently assumes batch_size=1. Minor but valid gap.
- `04-mlp--04-numerical-stability-and-init/pro/question_07_matrix_gradient_propagation.md` — Matrices labeled 'Jacobians' but are pre-defined constants; ambiguous whether activation derivatives are included.
- `04-mlp--06-dropout/free/question_12_coding.md` — Task 2 asks to 'calculate expected variance' but this requires running code; no analytic answer exists.
- `04-mlp--06-dropout/pro/question_14_coding_practical_analysis.md` — Question underspecifies required statistics, plots, and overfitting detection criterion for AdaptiveDropout.
- `05-builders--00-all/pro/model_construction_questions.md` — Multi-question compilation file with question body cut off; unclear which question(s) the student should answer.
- `05-builders--00-all/pro/parameters_question_00.md` — Answer options A–D stripped from the exam sheet; student answered without being able to select the labeled option.
- `05-builders--00-all/pro/parameters_question_01.md` — Labeled Multiple Choice but options were absent in the student's exam sheet.
- `05-builders--00-all/pro/parameters_question_02.md` — Options absent on exam sheet; question also uses invalid Python (model.parameters()[0]) without noting the error.
- `05-builders--00-all/pro/parameters_questions.md` — Multi-question compilation document; ambiguous whether student answers Q1 only or all questions (duplicating other files).
- `05-builders--00-all/pro/read_write_question_01.md` — Labeled Multiple Choice but answer options A–D were absent in student's exam sheet.
- `05-builders--00-all/pro/read_write_question_01.md` — MC question presented without answer options; student answered as free-response.
- `05-builders--00-all/pro/read_write_question_06.md` — Select-all-that-apply question missing option list; student could not identify option F (RNG states).
- `05-builders--00-all/pro/use_gpu_question_01.md` — MC question presented without answer options.
- `05-builders--00-all/pro/use_gpu_question_02.md` — MC question presented without answer options.
- `05-builders--00-all/pro/use_gpu_question_03.md` — MC question presented without answer options.
- `05-builders--00-all/pro/use_gpu_question_04.md` — MC question presented without answer options.
- `05-builders--00-all/pro/use_gpu_question_06.md` — MC question presented without answer options; student missed async pipeline parallelism option.
- `05-builders--02-parameters/free/question_09_application.md` — Open-ended question mixes parameter-management tools with XAI without clear scoping or depth requirements.
- `05-builders--03-init-param/free/question_02_foundational.md` — Student's uncertainty about MXNet/Jax defaults is justified; key's specific values not covered in the init-param section.
- `05-builders--04-lazy-init/free/question_03_foundational.md` — Question text exposes its own answers, making it a self-graded worksheet rather than a valid exam item.
- `05-builders--04-lazy-init/free/question_04_application.md` — 'Write code' requirement is ambiguous in scope for a 5-point question; pseudo-code vs syntax level not specified.
- `05-builders--04-lazy-init/free/question_07_application.md` — LSTM scenario is a poor fit for lazy initialization; embedding vocab size is known at definition time, not inferred lazily.
- `05-builders--06-read-write/free/question_03_foundational_easy.md` — Blank template has 5 slots but the answer has 4 tokens; mismatch is confusing.
- `05-builders--07-use-gpu/free/question_09_synthesis.md` — Asking for an 'architecture diagram in text' is inherently vague for a written exam.
- `05-builders--07-use-gpu/free/question_10_synthesis.md` — GIL and data transfer principles link is loosely explained in course; connection is not obvious.
- `05-builders--07-use-gpu/free/question_11_coding.md` — Boundary between 'bugs' (Task 1) and 'performance issues' (Task 2) is blurred in the given code.
- `01-preliminaries--01-index/pro/foundational_05_automatic_differentiation.md` — Correct answer hinges on recognising a rhetorical phrase; literal reading of 'forget calculus' is arguably false.

## Student impressions (selected)

- *01-preliminaries--02-ndarray--free--1*: Strong overall performance. The student demonstrates solid command of foundational and application-level tensor concepts (Q1-Q11) with high confidence and clarity. Performance dips to medium/low confidence on synthesis and coding questions (Q13-Q17), where the student correctly flags that some questions exceed the scope of the ndarray preliminaries chapter. The main weaknesses are (1) a technically imprecise TensorFlow answer in Q12, (2) a recommendation in Q13 that diverges from the key's preferred approach, and (3) an incomplete/conceptual implementation in Q17.
- *01-preliminaries--02-ndarray--pro--1*: Student demonstrated strong command of core ndarray/tensor concepts across all eight answered questions. Answers on foundational topics (tensor definition, creation functions, indexing, reshape) were precise and matched the official keys closely. Application-level answers (concatenation, in-place memory management, broadcasting) were substantively correct with accurate code and trade-off analysis. The student appropriately flagged two genuine issues: question 6's broadcasting scenario requires explicit reshaping that is not made obvious by the question wording, and question 8 asks about JAX and TensorFlow which are outside the scope of the d2l ndarray chapter. Question 9's 'identify which operations will work' phrasing is misleading because all three presented scenarios are valid.
- *01-preliminaries--03-pandas--free--1*: Strong performance across the board. The student demonstrates solid command of pandas preprocessing concepts, one-hot encoding, imputation strategies, and tensor conversion. The hard essay questions show genuine depth. The main gap is in Q7, where the student omits explicit handling of missing target values (Price NaN), which the key treats as a required pipeline step.
- *01-preliminaries--04-linear-algebra--free--1*: Strong performance across all difficulty levels. The student demonstrates solid command of linear algebra fundamentals (norms, matrix ops, tensor hierarchy), confident application to neural-network scenarios (batch norm, attention, neural layers), and reasonable depth on hard synthesis questions (PCA, ridge regression). A minor arithmetic discrepancy in Q4 (student's number 6,422,528 is actually correct while the official key states 6,291,456) and a justified ambiguity flag on Q5 sub-task 1 are the only notable points. The student's self-reported confidence and clarity ratings are accurate.
- *01-preliminaries--05-calculus--pro--1*: Strong performance across all 15 questions. The student demonstrates solid command of derivative definitions, rules, partial derivatives, gradients, chain rule, and backpropagation. Computational answers are accurate. Essay answers cover all required dimensions with appropriate mathematical depth. The student self-audited well on questions 10 and 11, flagging genuine (minor) ambiguities. The only substantive concern is that question 14 requires knowledge (focal loss, adaptive clipping schedules, OneCycleLR) that extends well beyond the d2l.ai calculus chapter, making it disproportionately demanding for its stated chapter scope.
- *01-preliminaries--06-autograd--free--1*: Strong performance across foundational and application questions; high conceptual accuracy on core autograd mechanics, gradient accumulation, detachment, and dynamic control flow. Minor gap in Q6 Part C (MXNet detail slightly off but correctly characterized). Synthesis and coding questions answered at an impressive depth. The student's flag on Q15 being too demanding is well-founded.
- *01-preliminaries--06-autograd--pro--1*: Strong overall performance across foundational, application, and synthesis questions. The student demonstrates solid understanding of autograd mechanics, gradient computation, detaching, dynamic control flow, and debugging. Main weaknesses: Q6 was answered as if incomplete (student missed the 4 explicit sub-questions including the Jacobian), and Q11 lacked implementation depth. Synthesis questions (Q10, Q11) drew on knowledge beyond the d2l autograd chapter, which the student self-flagged appropriately.
- *01-preliminaries--07-probability--free--1*: Strong performance across foundational and application questions. Arithmetic slip on Q6 E[E] (student got 0.02, which is actually correct; the official key has an error). Q13 Part B3 reasoning about over/under-estimation is incorrect. Q14 is a graduate-level essay question beyond chapter scope. Student correctly noted Part C of Q16 is missing, but incorrectly claimed Q15 does not exist.

## Recommendations

1. **Fix the 24 debatable-key questions first** — a grading key a well-prepared student can legitimately dispute is worse than a hard question (e.g. the linear-algebra parameter-count key `6,291,456` vs the arithmetically correct `6,422,528`).
2. **Re-scope the 'too demanding' synthesis questions** — a consistent pattern across topics: essay questions demanding MLOps tooling, transformer internals, Kalman filters or CUDA knowledge inside *preliminaries*-level chapters, with unrealistic time estimates. Either mark them as bonus/project work or move them to matching chapters.
3. **Reword the ambiguous stems** listed above — most need one clarifying sentence (which convention, which shape, whether parts are dependent).
4. Overall the bank is in good shape for production after these targeted edits: students found the questions clear (4.7/5) and fair, and the score distribution (86% for a well-prepared student) is reasonable for a course test.

---
*130 agents (65 students + 65 graders), Sonnet. Grader-visible unit summaries in `validation/results-student.json`; per-question transcripts in `validation/student-reports/`.*