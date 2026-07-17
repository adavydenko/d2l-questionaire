export const meta = {
  name: 'fix-student-flags',
  description: 'Repair questions flagged by the student experiment, per-kind fix policy, checked edits',
  whenToUse: 'Run after student-experiment. Build per-unit worklist JSONs first (items: {path, kind, note, grader:{...}} from the student-reports); args: {units: [{unit, worklist}]}.',
  phases: [
    { title: 'Fix', detail: 'apply per-kind fix policy to each flagged file', model: 'sonnet' },
    { title: 'Check', detail: 'verify each edited file', model: 'haiku' },
  ],
}

const FIX_SCHEMA = {
  type: 'object',
  properties: {
    fixes: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          path: { type: 'string' },
          kind: { type: 'string' },
          action: { type: 'string' },
        },
        required: ['path', 'kind', 'action'],
      },
    },
  },
  required: ['fixes'],
}

const CHECK_SCHEMA = {
  type: 'object',
  properties: {
    problems: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          path: { type: 'string' },
          description: { type: 'string' },
        },
        required: ['path', 'description'],
      },
    },
  },
  required: ['problems'],
}

const POLICY = `Fix policy by flag kind:
- debatable_key: Recompute the correct answer completely from scratch YOURSELF (arithmetic, shapes, code traces - do not trust the key, the student, or the grader note). If the official key is wrong, correct the key AND make the whole explanation consistent. If the key is actually right but the student's alternative reading was defensible, tighten the question stem so only the key's reading is valid, or explicitly address the alternative in the explanation.
- ambiguous_question: Add the missing constraint (which convention, which shape, whether parts depend on each other, what counts as an answer) so exactly one reading exists. Keep the difficulty and intent.
- missing_context: Add the needed information to the question stem (e.g. state the framework list, give the API signature, include the referenced facts), or narrow the affected sub-part to material the chapter covers.
- too_demanding: Do NOT delete content. Immediately after the metadata block add a scope note, e.g. "**Scope note:** Advanced synthesis question drawing on material beyond this chapter (<name the areas>). Intended as bonus/project work rather than a timed exam item." Update the Estimated Time to something realistic. If one sub-part is clearly detachable and far out of scope, you may mark it "(optional bonus)".
- unclear_wording: Reword the flagged passage; keep meaning and difficulty.

General rules: Read each file before editing (Edit tool, minimal in-place edits). Keep markdown structure. Never write escaped quotes (\\") into the file. Keep answer key and explanation mutually consistent after any change. If a file has a sibling <name>.harness.py, note in your action summary that the harness needs re-verification.`

const input = typeof args === 'string' ? JSON.parse(args) : args

const results = await pipeline(input.units, async (u) => {
  const fixed = await agent(
    `You are repairing draft exam questions for 3rd-year CS students (d2l.ai deep-learning course). A student-simulation experiment flagged problems in specific question files.\n\nRead your worklist JSON: ${u.worklist}\nIt lists items: {path, kind, note, grader:{...}} - "note" is the flag reason; "grader" holds the simulated student's answer and the official key summary where relevant (context, possibly imperfect - verify everything yourself against the actual file).\n\nFix EVERY item in the worklist.\n\n${POLICY}\n\nReturn one entry per item: path, kind, and action = 1-2 sentence description of the edit you made (or "no change needed - <reason>" if you conclude, after recomputing, that the flag was wrong).`,
    { label: `fix:${u.unit}`, phase: 'Fix', schema: FIX_SCHEMA, model: 'sonnet' }
  )
  if (!fixed) return null
  const check = await agent(
    `Quality-check recently edited exam question files. Worklist (original flags): ${u.worklist}\nEdits made:\n${JSON.stringify(fixed.fixes, null, 1)}\n\nFor each file: read it and verify (1) the flagged problem is actually resolved or convincingly justified as a non-issue, (2) the answer key and explanation are mutually consistent, (3) no escaped-quote (\\") artifacts or broken markdown were introduced. Return problems (empty array if all good), each with the file path and a short description.`,
    { label: `check:${u.unit}`, phase: 'Check', schema: CHECK_SCHEMA, model: 'haiku' }
  )
  const problems = check ? check.problems : []
  if (problems.length) {
    await agent(
      `Finish repairing these exam question files. A checker found remaining problems after a first fix pass:\n${JSON.stringify(problems, null, 1)}\n\nOriginal worklist for context: ${u.worklist}\n\n${POLICY}\n\nRead each listed file, resolve each remaining problem with minimal edits, keep answer key and explanation consistent, no escaped quotes. Reply with one line per file describing the final state.`,
      { label: `refix:${u.unit}`, phase: 'Fix', model: 'sonnet' }
    )
  }
  log(`${u.unit}: ${fixed.fixes.length} items fixed${problems.length ? `, ${problems.length} needed a second pass` : ''}`)
  return { unit: u.unit, fixes: fixed.fixes.map(f => ({ path: f.path, kind: f.kind, action: f.action.slice(0, 220) })), secondPass: problems.length }
})

const done = (results || []).filter(Boolean)
return {
  units: done.length,
  itemsFixed: done.reduce((n, r) => n + r.fixes.length, 0),
  noChange: done.reduce((n, r) => n + r.fixes.filter(f => f.action.toLowerCase().startsWith('no change')).length, 0),
  secondPasses: done.reduce((n, r) => n + r.secondPass, 0),
  details: done,
}
