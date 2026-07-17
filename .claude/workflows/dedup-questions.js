export const meta = {
  name: 'dedup-questions',
  description: 'Rework near-exact duplicate questions into different angles; keep intentional multi-angle coverage',
  whenToUse: 'Run after adding questions. Refresh near-duplicates first (python3 validation/lint.py), build cluster worklist JSONs ({topic, files:[abs paths], pairs:[{a,b,sim}]}); args: {units: [{id, worklist}]}. Caveat: pro-format files inflate similarity via "## Question Details" boilerplate - agents judge by reading.',
  phases: [
    { title: 'Dedup', detail: 'one agent per similarity cluster', model: 'sonnet' },
    { title: 'Check', detail: 'verify reworked questions', model: 'haiku' },
  ],
}

const DEDUP_SCHEMA = {
  type: 'object',
  properties: {
    actions: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          file: { type: 'string' },
          action: { type: 'string', enum: ['keep', 'reworked', 'deleted'] },
          note: { type: 'string' },
        },
        required: ['file', 'action', 'note'],
      },
    },
  },
  required: ['actions'],
}

const CHECK_SCHEMA = {
  type: 'object',
  properties: {
    problems: {
      type: 'array',
      items: {
        type: 'object',
        properties: { file: { type: 'string' }, description: { type: 'string' } },
        required: ['file', 'description'],
      },
    },
  },
  required: ['problems'],
}

const POLICY = `Deduplication policy (set by the course owner):
- Questions testing the SAME core concept from DIFFERENT angles are GOOD and must be kept - they validate the student's knowledge better. Do not touch them.
- NEAR-EXACT formulations are not allowed. For each near-exact pair, keep the stronger/better-written question unchanged and REWORK the other so it tests the same concept from a genuinely different angle: a different scenario, reversed direction (compute->diagnose, identify-error->predict-output, definition->counterexample), a different Bloom level, or a different answer format. The reworked question must stay within the chapter's scope, keep roughly the same difficulty, and its answer key + explanation must be rewritten consistently.
- Files that are literal or near-literal COPIES of another file are deleted with: git rm "<path>" - deletion is allowed ONLY for such literal copies, never for merely-similar questions.
- Free and pro sets are different tiers; overlap BETWEEN free and pro is more acceptable than within one tier, but near-verbatim identical wording still needs rework on one side (prefer reworking the weaker one; when equal, rework the free one).
- If a reworked file has a sibling <name>.harness.py, note in your action that the harness needs re-verification.`

const input = typeof args === 'string' ? JSON.parse(args) : args

const results = await pipeline(input.units, async (u) => {
  const res = await agent(
    `You are deduplicating draft exam questions for a deep-learning course (d2l.ai). Read the cluster worklist JSON: ${u.worklist}\nIt lists files in one similarity cluster and the detected near-duplicate pairs with similarity scores (0.72-1.0; the score is a hint - judge by reading).\n\nRead EVERY file in the cluster, then apply this policy:\n\n${POLICY}\n\nWork through the pairs from highest similarity down. After your edits, no two files in the cluster may share a near-identical formulation. Use the Edit tool for reworks (never introduce escaped \\" quotes); use Bash git rm only for literal copies. Return one action per file in the cluster (including untouched ones as "keep"), with a 1-line note (for reworks: what the new angle is).`,
    { label: `dedup:${u.id}`, phase: 'Dedup', schema: DEDUP_SCHEMA, model: 'sonnet' }
  )
  if (!res) return null
  const reworked = res.actions.filter(a => a.action === 'reworked')
  if (reworked.length) {
    const check = await agent(
      `Quality-check these recently REWORKED exam questions:\n${reworked.map(r => r.file).join('\n')}\n\nFor each: read it and verify (1) it is a complete, coherent question (stem, options if MCQ, answer key, explanation all present and mutually consistent); (2) the answer key is factually correct; (3) no escaped-quote artifacts or broken markdown. Return problems (empty if all good).`,
      { label: `check:${u.id}`, phase: 'Check', schema: CHECK_SCHEMA, model: 'haiku' }
    )
    if (check && check.problems.length) {
      await agent(
        `Repair these reworked exam question files - a checker found problems:\n${JSON.stringify(check.problems, null, 1)}\n\nRead each file, fix the listed problems with minimal edits, keep the question's new angle, keep answer key and explanation consistent. Reply with one line per file.`,
        { label: `refix:${u.id}`, phase: 'Dedup', model: 'sonnet' }
      )
    }
  }
  const counts = { keep: 0, reworked: 0, deleted: 0 }
  for (const a of res.actions) counts[a.action]++
  log(`${u.id}: keep ${counts.keep} / reworked ${counts.reworked} / deleted ${counts.deleted}`)
  return { id: u.id, actions: res.actions }
})

const done = (results || []).filter(Boolean)
const totals = { keep: 0, reworked: 0, deleted: 0 }
for (const r of done) for (const a of r.actions) totals[a.action]++
return { totals, clusters: done }
