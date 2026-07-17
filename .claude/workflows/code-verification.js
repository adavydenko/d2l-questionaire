export const meta = {
  name: 'code-verification',
  description: 'Execute code from coding questions in the local venv, verify answer-key claims against real output, fix mismatches',
  whenToUse: 'Run for NEW coding questions (check_sync.py reports them as UNCOVERED) or after bumping validation/requirements.txt. args: {coding: [abs paths of coding question .md files], syntax: [abs paths of files with unparseable python fences, may be empty]}. Harnesses are written as sibling <name>.harness.py files; stamp them afterwards with check_sync.py --stamp.',
  phases: [
    { title: 'Execute', detail: 'harness per coding question: run, compare, fix', model: 'sonnet' },
    { title: 'Fences', detail: 'fix mislabeled/indented python blocks', model: 'sonnet' },
  ],
}

const CODE_SCHEMA = {
  type: 'object',
  properties: {
    file: { type: 'string' },
    status: { type: 'string', enum: ['verified', 'fixed', 'partial', 'skipped'] },
    claimsChecked: { type: 'number' },
    mismatchesFixed: { type: 'number' },
    notes: { type: 'string' },
  },
  required: ['file', 'status', 'claimsChecked', 'mismatchesFixed', 'notes'],
}

const FENCE_SCHEMA = {
  type: 'object',
  properties: {
    results: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          file: { type: 'string' },
          action: { type: 'string' },
        },
        required: ['file', 'action'],
      },
    },
  },
  required: ['results'],
}

const PY = '/Users/adavydenko/Projects/d2l-questionaire/.venv/bin/python'

const input = typeof args === 'string' ? JSON.parse(args) : args

const [codeResults, fenceResults] = await parallel([
  () => pipeline(input.coding, async (file) => {
    const harnessPath = file.replace(/\.md$/, '.harness.py')
    return await agent(
      `You are verifying a coding exam question by EXECUTING its code (deep-learning course, d2l.ai). Question file:\n${file}\n\nEnvironment: ${PY} (see validation/requirements.txt for pinned versions; CPU only; macOS). Use the Bash tool to run code.\n\nProcedure:\n1. Read the question file. List every TESTABLE claim: predicted/expected outputs, computed values (means, gradients, shapes, parameter counts), "this code raises X", "prints Y", behavior assertions in the answer key.\n2. Write a self-contained harness to this exact sibling path: ${harnessPath}\nStart the file with this header (fill in today's date and the installed versions):\n# HARNESS for: <question basename> (same folder)\n# QUESTION-SHA256: PENDING\n# VERIFIED: PENDING | <versions>\n# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)\n# RUN: .venv/bin/python "<this file>"\nThen a docstring listing the claims, then the code. Rules: add missing imports; set seeds (torch.manual_seed(42); numpy/random too) ONLY where the question's own code has randomness the claims depend on; force CPU (replace cuda devices); matplotlib: use Agg backend, never plt.show(); any file I/O goes to /tmp; keep sizes/epochs small enough to finish in under 60 seconds (shrink epochs if needed and note it); print each claimed quantity clearly labelled and assert the claimed values.\n3. Run it: "${PY}" "${harnessPath}" - debug HARNESS bugs (your own assembly mistakes) freely, but never paper over QUESTION bugs.\n4. Compare actual output to each claim. Rounding/format differences at the key's stated precision are OK.\n5. If a claim is genuinely wrong, or answer code raises errors: fix the QUESTION FILE minimally with the Edit tool (correct values/code, keep answer key and explanation consistent), then RE-RUN the harness to confirm the corrected values. If code fails purely due to a current-API change, update the code to the current API and note it. If the question asks students to predict exact outputs of unseeded random code, add an explicit seed to the question's code and set the key values from the seeded run.\n6. If claims about GPU-only behavior can't be executed on CPU, verify the rest and return status "partial". If the file has NO executable claims (pure design/pseudocode), return "skipped" with the reason and delete the harness file if you created one.\n\nStatus: verified (all claims held), fixed (edited the question; re-run confirms), partial, skipped. notes: <=60 words on what was checked/changed. Leave the harness file in place (it is the reproducible evidence); the orchestrator will stamp its SHA afterwards.`,
      { label: `exec:${file.split('/').pop()}`, phase: 'Execute', schema: CODE_SCHEMA, model: 'sonnet' }
    )
  }),
  () => (async () => {
    if (!input.syntax || !input.syntax.length) return []
    const chunks = []
    for (let i = 0; i < input.syntax.length; i += 5) chunks.push(input.syntax.slice(i, i + 5))
    return (await parallel(chunks.map((files, ci) => () => agent(
      `These exam question files contain fenced \`\`\`python blocks that FAIL to parse (ast.parse) - almost always mislabeled or misformatted fences, not logic bugs:\n${files.join('\n')}\n\nFor each file: find the failing python blocks and fix with MINIMAL edits:\n- stray leading indentation on otherwise-valid code -> dedent the block\n- math/pseudocode (||x||, unicode symbols, prose bullets) -> relabel the fence from \`\`\`python to \`\`\`text (or rewrite the 1-2 offending lines as valid python if clearly better)\n- IPython-isms (%matplotlib, obj?) -> relabel fence to \`\`\`text or convert to valid python (help(obj))\n- deliberately incomplete code the students must fill in -> leave as is ONLY if it contains explicit placeholders (____, ..., TODO); otherwise make it parse\nNever change the meaning of a question or answer. Verify with: ${PY} ../../validation/harness/syntax_gate.py or by ast.parse on the block. Return one entry per file describing what you did.`,
      { label: `fences:${ci + 1}`, phase: 'Fences', schema: FENCE_SCHEMA, model: 'sonnet' }
    )))).filter(Boolean).flatMap(r => r.results)
  })(),
])

const done = (codeResults || []).filter(Boolean)
const counts = { verified: 0, fixed: 0, partial: 0, skipped: 0 }
for (const r of done) counts[r.status] = (counts[r.status] || 0) + 1
log(`code: ${JSON.stringify(counts)}; fences: ${(fenceResults || []).length} files`)
return {
  counts,
  claimsChecked: done.reduce((n, r) => n + r.claimsChecked, 0),
  mismatchesFixed: done.reduce((n, r) => n + r.mismatchesFixed, 0),
  files: done,
  fences: fenceResults || [],
}
