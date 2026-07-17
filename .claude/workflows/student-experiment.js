export const meta = {
  name: 'student-experiment',
  description: 'Simulated 3rd-year students take the exams (no answer keys), graders score against keys and diagnose mismatches',
  whenToUse: 'Run after questions pass validation. First build answer-free exam sheets with validation/make_exam.py; args: {reportDir, units: [{slug, variant, examDir, origDir, start, end}]} (start/end are 1-based indices into the sorted exam files; keep units to <=18 questions).',
  phases: [
    { title: 'Exam', detail: 'student agents sit each test session', model: 'sonnet' },
    { title: 'Grade', detail: 'score answers vs keys, diagnose mismatches', model: 'sonnet' },
  ],
}

const STUDENT_SCHEMA = {
  type: 'object',
  properties: {
    answers: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          file: { type: 'string' },
          answer: { type: 'string' },
          confidence: { type: 'string', enum: ['high', 'medium', 'low'] },
          clarity: { type: 'number' },
          issues: { type: 'string' },
        },
        required: ['file', 'answer', 'confidence', 'clarity', 'issues'],
      },
    },
    overallComment: { type: 'string' },
  },
  required: ['answers', 'overallComment'],
}

const GRADE_SCHEMA = {
  type: 'object',
  properties: {
    n: { type: 'number' },
    correct: { type: 'number' },
    partial: { type: 'number' },
    incorrect: { type: 'number' },
    avgClarity: { type: 'number' },
    flagged: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          file: { type: 'string' },
          kind: { type: 'string', enum: ['ambiguous_question', 'debatable_key', 'missing_context', 'unclear_wording', 'too_demanding'] },
          note: { type: 'string' },
        },
        required: ['file', 'kind', 'note'],
      },
    },
  },
  required: ['n', 'correct', 'partial', 'incorrect', 'avgClarity', 'flagged'],
}

const input = typeof args === 'string' ? JSON.parse(args) : args

const results = await pipeline(input.units, async (unit) => {
  const label = `${unit.slug}--${unit.variant}--${unit.start}`
  const student = await agent(
    `ROLE-PLAY EXPERIMENT: You are a 3rd-year computer-science student. You recently studied the "${unit.slug.replace(/--/g, ' / ')}" topic of the d2l.ai "Dive into Deep Learning" course, did the exercises, and have solid but not perfect knowledge - you know the concepts and PyTorch basics, but you are NOT a domain expert and should not answer like one.\n\nYou are sitting a test. The exam sheets are the .md files in this directory (sorted alphabetically, take files number ${unit.start} through ${unit.end} inclusive):\n${unit.examDir}\n\nList the directory, then read and answer EVERY question in your range, in order. For each question return:\n- file: the file name (basename only)\n- answer: your honest answer. For multiple choice give the letter plus one sentence of reasoning. For short-answer/essay give 2-6 sentences. For coding questions describe your approach and key code in a few lines (no need for complete programs).\n- confidence: high / medium / low\n- clarity: 1-5 how understandable the question is AS A STUDENT (5 = crystal clear; 1 = could not understand what is being asked)\n- issues: '' if none, otherwise a short note: ambiguous wording, missing context you'd need, several options seem correct, question seems to reference material you never saw, unreasonably long, etc.\n\nBe honest: if you genuinely don't know or the question is confusing, give your best guess, low confidence, and say why in issues - that is exactly the data this experiment needs. Do not skip questions. In overallComment, give 2-3 sentences on how the whole test felt (difficulty, length, fairness).`,
    { label: `exam:${label}`, phase: 'Exam', schema: STUDENT_SCHEMA, model: 'sonnet' }
  )
  if (!student || !student.answers || !student.answers.length) return null
  const grade = await agent(
    `You are grading a simulated student's exam for the deep-learning topic "${unit.slug}" (${unit.variant} set). The student answered from exam sheets that had the answer keys removed.\n\nOfficial question files (WITH answer keys) are in:\n${unit.origDir}\n\nStudent's answers:\n${JSON.stringify(student.answers, null, 1)}\n\nFor EACH student answer: read the matching official file (same basename) in the directory above, compare the student's answer to the official answer key, and grade it:\n- result: correct (matches the key or is substantively equivalent) / partial (right direction, incomplete) / incorrect\n- diagnosis (only for partial/incorrect): student_error | ambiguous_question (the wording admits multiple readings) | debatable_key (the student's answer is defensible and the official key is arguably wrong or not uniquely correct) | missing_context (unanswerable without material the student could not have)\nAlso evaluate the student's clarity complaints: a complaint is 'justified' if you agree the question is genuinely unclear.\n\nThen do TWO things:\n1. Write (Write tool) the full per-question detail as JSON to this exact path: ${input.reportDir}/${unit.slug}--${unit.variant}--${unit.start}.json - format: {"unit": "${label}", "overallComment": <student's comment>, "questions": [{"file", "studentAnswer", "confidence", "clarity", "studentIssues", "result", "diagnosis", "keyAnswer" (one line), "note"}]}\n2. Return the compact structured summary: n, correct, partial, incorrect, avgClarity (mean of the student's clarity ratings, 1 decimal), and flagged = every question where diagnosis is NOT student_error, or where a clarity complaint is justified (kind = the diagnosis, or 'unclear_wording'/'too_demanding' for justified complaints on otherwise-correct answers; note <= 25 words).`,
    { label: `grade:${label}`, phase: 'Grade', schema: GRADE_SCHEMA, model: 'sonnet' }
  )
  if (!grade) return null
  log(`${label}: ${grade.correct}/${grade.n} correct, clarity ${grade.avgClarity}, ${grade.flagged.length} flagged`)
  return { unit: label, slug: unit.slug, variant: unit.variant, ...grade }
})

const done = (results || []).filter(Boolean)
const tot = { n: 0, correct: 0, partial: 0, incorrect: 0 }
for (const r of done) { tot.n += r.n; tot.correct += r.correct; tot.partial += r.partial; tot.incorrect += r.incorrect }
return { totals: tot, units: done }
