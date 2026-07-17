export const meta = {
  name: 'validate-questions',
  description: 'Validate student test questions with Haiku agents, adversarially verify findings, write per-topic reports',
  whenToUse: 'Run over topics containing NEW or edited questions. args: {reportDir, topics: [{slug, path}]} where path is the topic dir containing questions/{free,pro}.',
  phases: [
    { title: 'Inventory', detail: 'list question files per topic', model: 'haiku' },
    { title: 'Validate', detail: 'rubric check in batches of 5', model: 'haiku' },
    { title: 'Verify', detail: 'adversarial refutation of critical/major findings', model: 'haiku' },
    { title: 'CrossSet', detail: 'free vs pro overlap and coverage per topic', model: 'haiku' },
    { title: 'Report', detail: 'write validation/reports/<topic>.md', model: 'haiku' },
  ],
}

const FILES_SCHEMA = {
  type: 'object',
  properties: {
    free: { type: 'array', items: { type: 'string' } },
    pro: { type: 'array', items: { type: 'string' } },
  },
  required: ['free', 'pro'],
}

const RESULTS_SCHEMA = {
  type: 'object',
  properties: {
    results: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          file: { type: 'string' },
          verdict: { type: 'string', enum: ['PASS', 'FIX', 'REJECT'] },
          issues: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                criterion: { type: 'string', enum: ['answer_correctness', 'single_answer', 'explanation_consistency', 'code_validity', 'self_containment', 'clarity', 'metadata', 'wording'] },
                severity: { type: 'string', enum: ['critical', 'major', 'minor'] },
                description: { type: 'string' },
                suggested_fix: { type: 'string' },
              },
              required: ['criterion', 'severity', 'description'],
            },
          },
        },
        required: ['file', 'verdict', 'issues'],
      },
    },
  },
  required: ['results'],
}

const VERIFY_SCHEMA = {
  type: 'object',
  properties: {
    verdicts: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          index: { type: 'number' },
          refuted: { type: 'boolean' },
          reasoning: { type: 'string' },
        },
        required: ['index', 'refuted', 'reasoning'],
      },
    },
  },
  required: ['verdicts'],
}

const SUMMARY_SCHEMA = {
  type: 'object',
  properties: {
    reportPath: { type: 'string' },
    topIssues: { type: 'array', items: { type: 'string' } },
    freeVsPro: { type: 'string' },
  },
  required: ['reportPath', 'topIssues', 'freeVsPro'],
}

const RUBRIC = `Apply this rubric to EACH question file (read each file with the Read tool first):
1. answer_correctness - is the marked correct answer factually correct? Use your own deep-learning / Python / PyTorch knowledge as ground truth.
2. single_answer - for multiple choice: exactly one defensible correct option; distractors plausible but clearly wrong.
3. explanation_consistency - the explanation supports the marked answer; no internal contradictions (e.g. explanation argues B while the key says C).
4. code_validity - code is syntactically valid; claimed outputs/behavior are correct when traced BY READING (do NOT execute code).
5. self_containment - IMPORTANT CALIBRATION: these are course questions for students who have STUDIED the referenced d2l.ai chapter, so referencing "the chapter" or "the material" is normal and acceptable. Flag as major only when the question tests trivia about the text itself rather than the subject (e.g. "which frameworks does the chapter demonstrate", "what does Section 2.2.2 show") - and as critical ONLY if the question is unanswerable even for someone who studied the topic (e.g. broken {{template}} references).
6. clarity - unambiguous wording, well-formed options, no phrasing that gives the answer away.
7. metadata - declared question type matches the actual format; difficulty label plausible; question/answer/explanation sections present.
8. wording - spelling, grammar, awkward or confusing phrasing, inconsistent terminology, LLM artifacts (e.g. generator footers, {{template}} leftovers), markdown glitches. Put a concrete rewording in suggested_fix.

Severity calibration - be skeptical but not pedantic:
- critical: the marked answer is factually wrong; code or logic is broken in a way that invalidates the answer key; the question is unanswerable or self-contradictory.
- major: a second MCQ option is also defensible; explanation contradicts the answer key; a claimed code output is incorrect; question tests recall of the text rather than the subject.
- minor: style, grammar, LLM artifacts, metadata mismatches, mild clarity issues.

Do NOT invent issues. A plainly correct, clear question deserves PASS with issues: []. Verdicts: PASS = production-ready as is; FIX = usable after the listed edits; REJECT = has a critical problem. Use the exact absolute file path in "file".`

function slugFile(f) { return f.split('/').pop() }
function variantOf(f) { return f.includes('/free/') ? 'free' : 'pro' }

async function verifyQuestion(topic, q) {
  const indexed = q.issues.map((iss, i) => ({ index: i, criterion: iss.criterion, severity: iss.severity, description: iss.description }))
  const serious = indexed.filter(i => i.severity !== 'minor')
  const issues = q.issues.map(i => ({ criterion: i.criterion, severity: i.severity, description: i.description, suggested_fix: i.suggested_fix || '', refuted: false, verify_note: '' }))
  if (serious.length) {
    const v = await agent(
      `You are an independent adversarial verifier for exam questions about deep learning (d2l.ai course, 3rd-year CS students). A reviewer claims the following issues in the question file:\n${q.file}\n\nRead the file yourself with the Read tool, then try to REFUTE each claim using your own knowledge of deep learning, Python and PyTorch. A claim stands (refuted=false) only if it is clearly correct. If the claim is wrong, exaggerated, or a matter of taste rather than a defect, mark refuted=true and explain why in one or two sentences.\n\nIMPORTANT: You do NOT have access to the d2l.ai book. Never refute or uphold a claim based on what you believe the book's text contains (specific dates, sections, which frameworks a chapter demonstrates) - you cannot verify that. Judge self_containment claims only on whether someone who studied the topic could answer; judge technical claims only on the file content and general knowledge.\n\nClaims:\n${JSON.stringify(serious, null, 1)}\n\nReturn one verdict per claim index.`,
      { label: `verify:${slugFile(q.file)}`, phase: 'Verify', schema: VERIFY_SCHEMA, model: 'haiku' }
    )
    if (v && v.verdicts) {
      for (const vd of v.verdicts) {
        const t = issues[vd.index]
        if (t) { t.refuted = !!vd.refuted; t.verify_note = vd.reasoning || '' }
      }
    }
  }
  const confirmed = issues.filter(i => !i.refuted)
  let verdict = 'PASS'
  if (confirmed.some(i => i.severity === 'critical')) verdict = 'REJECT'
  else if (confirmed.some(i => i.severity === 'major')) verdict = 'FIX'
  else if (confirmed.length) verdict = q.verdict === 'PASS' ? 'PASS' : 'FIX'
  return { file: q.file, verdict, validatorVerdict: q.verdict, issues, refutedCount: issues.length - confirmed.length }
}

async function validateBatch(topic, batch) {
  const res = await agent(
    `You are validating draft exam questions for 3rd-year computer-science students studying deep learning with the d2l.ai book. Validate these ${batch.files.length} question files (variant: ${batch.variant}, topic: ${topic.slug}):\n${batch.files.join('\n')}\n\n${RUBRIC}`,
    { label: `validate:${topic.slug}:${batch.variant}:${batch.idx}`, phase: 'Validate', schema: RESULTS_SCHEMA, model: 'haiku' }
  )
  if (!res || !res.results) return []
  const verified = await parallel(res.results.map(q => () => verifyQuestion(topic, q)))
  return verified.filter(Boolean)
}

async function crossSet(topic, inv) {
  if (!inv.free.length || !inv.pro.length) return 'Only one variant present in this topic; free-vs-pro comparison not applicable.'
  return await agent(
    `Compare the "free" and "pro" question sets for the deep-learning course topic "${topic.slug}".\nFree files:\n${inv.free.join('\n')}\nPro files:\n${inv.pro.join('\n')}\n\nRead the files (at minimum each title, question stem and difficulty). Report concisely, under 300 words, as plain text with three labelled parts: (1) OVERLAP - pairs that test essentially the same thing (dedup candidates; name both files); (2) GAPS - notable coverage gaps for this topic; (3) COMPARISON - which set is stronger overall and why, 2-3 sentences. Your final message must be just this report text.`,
    { label: `cross:${topic.slug}`, phase: 'CrossSet', model: 'haiku' }
  )
}

const input = typeof args === 'string' ? JSON.parse(args) : args
const REPORT_DIR = input.reportDir

const summaries = await pipeline(input.topics, async (topic) => {
  const inv = await agent(
    `List the question files for topic directory: "${topic.path}". Look in "${topic.path}/questions/free" and "${topic.path}/questions/pro" (one may be missing or empty). Include ONLY individual question files (typically named question_*.md). EXCLUDE README.md, question_set_summary.md, SUMMARY.md, research plans, *_complete_content.md, *.harness.py and any other non-question files. Return absolute paths, grouped into "free" and "pro" arrays (empty array if none).`,
    { label: `inventory:${topic.slug}`, phase: 'Inventory', schema: FILES_SCHEMA, model: 'haiku' }
  )
  if (!inv) return null
  const batches = []
  for (const variant of ['free', 'pro']) {
    const files = inv[variant] || []
    for (let i = 0; i < files.length; i += 5) {
      batches.push({ variant, idx: 1 + Math.floor(i / 5), files: files.slice(i, i + 5) })
    }
  }
  log(`${topic.slug}: ${(inv.free || []).length} free + ${(inv.pro || []).length} pro questions in ${batches.length} batches`)
  const [batchResults, cross] = await parallel([
    () => parallel(batches.map(b => () => validateBatch(topic, b))),
    () => crossSet(topic, inv),
  ])
  const questions = (batchResults || []).filter(Boolean).flat().filter(Boolean)
  const counts = { PASS: 0, FIX: 0, REJECT: 0 }
  const byVariant = { free: { PASS: 0, FIX: 0, REJECT: 0 }, pro: { PASS: 0, FIX: 0, REJECT: 0 } }
  for (const q of questions) { counts[q.verdict]++; byVariant[variantOf(q.file)][q.verdict]++ }
  log(`${topic.slug}: PASS ${counts.PASS} / FIX ${counts.FIX} / REJECT ${counts.REJECT}`)
  const payload = questions.map(q => ({
    file: q.file,
    verdict: q.verdict,
    confirmed_issues: q.issues.filter(i => !i.refuted),
    refuted_claims: q.issues.filter(i => i.refuted).map(i => ({ criterion: i.criterion, description: i.description, refutation: i.verify_note })),
  }))
  const countsLine = `total ${questions.length}: PASS ${counts.PASS}, FIX ${counts.FIX}, REJECT ${counts.REJECT} | free: PASS ${byVariant.free.PASS}, FIX ${byVariant.free.FIX}, REJECT ${byVariant.free.REJECT} | pro: PASS ${byVariant.pro.PASS}, FIX ${byVariant.pro.FIX}, REJECT ${byVariant.pro.REJECT}`
  const summary = await agent(
    `Write a validation report for the deep-learning course topic "${topic.slug}" using the Write tool, to this exact path: ${REPORT_DIR}/${topic.slug}.md\n\nAUTHORITATIVE COUNTS (computed programmatically - your summary table MUST use exactly these numbers): ${countsLine}\n\nData (per-question verdicts; "confirmed_issues" survived adversarial verification, "refuted_claims" did not and must NOT be listed as defects):\n${JSON.stringify(payload, null, 1)}\n\nCross-set (free vs pro) analysis:\n${cross || 'n/a'}\n\nReport structure (markdown): title; summary table of PASS/FIX/REJECT counts split by free/pro variant using the authoritative counts above; a per-question table with EXACTLY one row per question in the data, no more, no fewer (file name | variant | verdict | one-line issue summary or "clean"); a "Rejected questions" section detailing each REJECT with its critical issues and suggested fixes; a "Questions needing fixes" section listing each FIX file with its confirmed issues and suggested fixes; a short "Wording and artifacts" section for recurring minor issues; the cross-set analysis verbatim; a one-line note on how many reviewer claims were refuted during verification. Keep it factual, no invented content. After writing the file, return the structured summary (reportPath = the path you wrote, topIssues = up to 5 most important recurring or serious issues as short strings, freeVsPro = 1-2 sentence comparison).`,
    { label: `report:${topic.slug}`, phase: 'Report', schema: SUMMARY_SCHEMA, model: 'haiku' }
  )
  return {
    topic: topic.slug,
    reportPath: summary ? summary.reportPath : `${REPORT_DIR}/${topic.slug}.md`,
    counts,
    byVariant,
    rejects: questions.filter(q => q.verdict === 'REJECT').map(q => ({ file: q.file, issue: (q.issues.find(i => !i.refuted && i.severity === 'critical') || { description: '' }).description.slice(0, 200) })),
    fixes: questions.filter(q => q.verdict === 'FIX').map(q => ({ file: q.file, issue: (q.issues.filter(i => !i.refuted).sort((a, b) => (a.severity === 'major' ? 0 : 1) - (b.severity === 'major' ? 0 : 1))[0] || { description: '' }).description.slice(0, 160) })),
    topIssues: summary ? summary.topIssues : [],
    freeVsPro: summary ? summary.freeVsPro : '',
  }
})

const done = (summaries || []).filter(Boolean)
const totals = { PASS: 0, FIX: 0, REJECT: 0 }
for (const s of done) { totals.PASS += s.counts.PASS; totals.FIX += s.counts.FIX; totals.REJECT += s.counts.REJECT }
return { totals, topics: done }
