export const meta = {
  name: 'fix-questions',
  description: 'Apply confirmed validation fixes to flagged question files, re-check each edit',
  whenToUse: 'Run after validate-questions. args: {topics: [{slug, path, reportPath, fix, reject}]} where reportPath is the per-topic validation report and fix/reject are the expected counts from the validate run.',
  phases: [
    { title: 'Plan', detail: 'extract flagged files + issues from per-topic reports', model: 'haiku' },
    { title: 'Fix', detail: 'edit each flagged question', model: 'sonnet' },
    { title: 'Check', detail: 're-validate each edited file', model: 'haiku' },
  ],
}

const PLAN_SCHEMA = {
  type: 'object',
  properties: {
    items: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          file: { type: 'string' },
          verdict: { type: 'string', enum: ['FIX', 'REJECT'] },
          issues: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                severity: { type: 'string' },
                description: { type: 'string' },
                suggested_fix: { type: 'string' },
              },
              required: ['severity', 'description'],
            },
          },
        },
        required: ['file', 'verdict', 'issues'],
      },
    },
  },
  required: ['items'],
}

const CHECK_SCHEMA = {
  type: 'object',
  properties: {
    verdict: { type: 'string', enum: ['PASS', 'FIX', 'REJECT'] },
    issues: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          severity: { type: 'string', enum: ['critical', 'major', 'minor'] },
          description: { type: 'string' },
        },
        required: ['severity', 'description'],
      },
    },
  },
  required: ['verdict', 'issues'],
}

function slugFile(f) { return f.split('/').pop() }

async function fixOne(topic, item) {
  let remaining = null
  for (let attempt = 1; attempt <= 2; attempt++) {
    const fixSummary = await agent(
      `You are repairing a draft exam question for 3rd-year CS students studying deep learning (d2l.ai course). Edit this file IN PLACE using the Edit tool:\n${item.file}\n\nA validation pass (verdict: ${item.verdict}) confirmed these issues:\n${JSON.stringify(item.issues, null, 1)}\n${remaining ? `\nA previous repair attempt left these remaining problems - fix them too:\n${JSON.stringify(remaining, null, 1)}\n` : ''}\nRules:\n- Read the file first. Apply the MINIMAL edits that fully resolve each issue; keep the question's intent, difficulty, structure and markdown format.\n- Treat "suggested_fix" texts as hints only - they may themselves be wrong. Recompute every numeric output, gradient, shape and code trace YOURSELF before writing it; make code valid for current PyTorch (no deprecated APIs).\n- If the marked answer key is wrong, correct the answer key AND make the explanation consistent with it (including why-others-are-wrong text).\n- If an issue says the question tests recall of the book's text rather than the subject, reword the stem so it is answerable from subject knowledge (e.g. include the needed context in the stem).\n- Remove any leftover LLM artifacts. Fix grammar/wording issues flagged. Never write escaped quotes (\\") into markdown.\n- If the file has a sibling <name>.harness.py, your edit makes it stale: note that in your summary so the harness gets re-verified.\n- Do NOT add reviewer-style comments or change files other than this one.\n\nWhen done, reply with a compact summary of the changes you made (max 3 short bullet lines, plain text).`,
      { label: `fix:${slugFile(item.file)}${attempt > 1 ? ':retry' : ''}`, phase: 'Fix', model: 'sonnet' }
    )
    const check = await agent(
      `Re-validate this exam question file after repairs: ${item.file}\n\nRead it and judge: (1) the marked correct answer is factually correct (use your own deep-learning/Python/PyTorch knowledge); (2) exactly one defensible answer for MCQ; (3) explanation consistent with the answer key; (4) any code is valid and claimed outputs correct when traced by reading; (5) clear, self-contained wording with no LLM artifacts or broken markdown.\n\nVerdict: PASS if production-ready; FIX if minor issues remain; REJECT only for a factually wrong answer key or broken logic. List remaining issues (empty if PASS). Do not invent issues.`,
      { label: `check:${slugFile(item.file)}`, phase: 'Check', schema: CHECK_SCHEMA, model: 'haiku' }
    )
    const seriousLeft = check ? check.issues.filter(i => i.severity !== 'minor') : []
    if (!check || (check.verdict !== 'REJECT' && seriousLeft.length === 0)) {
      return { file: item.file, was: item.verdict, status: 'fixed', summary: String(fixSummary || '').slice(0, 400), check: check ? check.verdict : 'unchecked' }
    }
    remaining = seriousLeft
  }
  return { file: item.file, was: item.verdict, status: 'manual-review', summary: '', check: JSON.stringify(remaining).slice(0, 300) }
}

const input = typeof args === 'string' ? JSON.parse(args) : args

const results = await pipeline(input.topics, async (topic) => {
  const plan = await agent(
    `Read the validation report file: ${topic.reportPath}\n\nExtract every question with verdict FIX or REJECT, with its confirmed issues and suggested fixes ("Rejected questions" and "Questions needing fixes" sections; cross-check the per-question table so no FIX/REJECT file is missed). Expected counts for this topic: ${topic.fix} FIX and ${topic.reject} REJECT.\n\nThe report may use bare file names; convert each to an ABSOLUTE path under "${topic.path}/questions/free/" or "${topic.path}/questions/pro/" according to its variant, and verify each path exists (ls or Glob) before returning. Skip issues explicitly marked as refuted.`,
    { label: `plan:${topic.slug}`, phase: 'Plan', schema: PLAN_SCHEMA, model: 'haiku' }
  )
  if (!plan || !plan.items.length) return { topic: topic.slug, fixed: [], manual: [] }
  const outcomes = (await parallel(plan.items.map(it => () => fixOne(topic, it)))).filter(Boolean)
  const fixed = outcomes.filter(o => o.status === 'fixed')
  const manual = outcomes.filter(o => o.status === 'manual-review')
  log(`${topic.slug}: repaired ${fixed.length}/${outcomes.length}${manual.length ? `, ${manual.length} need manual review` : ''}`)
  return { topic: topic.slug, fixed, manual }
})

const done = (results || []).filter(Boolean)
return {
  repaired: done.reduce((n, t) => n + t.fixed.length, 0),
  manualReview: done.reduce((n, t) => n + t.manual.length, 0),
  topics: done,
}
