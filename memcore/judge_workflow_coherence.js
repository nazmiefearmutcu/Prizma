export const meta = {
  name: 'memcore-blind-judge-coherence',
  description: 'EXPLORATORY robustness panel for PR-2026-11-14-01: same blinded items, judged on grammar and meaning only (spelling ignored)',
  phases: [
    { title: 'Judge', detail: 'one Haiku judge per batch file; spelling explicitly ignored' },
    { title: 'Retry', detail: 'a batch with <90% of its ids returned is re-judged once' },
  ],
}

// args: { batchDir: "<absolute path to .../judge>", nBatches: 10 }
const BATCH_DIR = args.batchDir
const N = args.nBatches || 10

const SCHEMA = {
  type: 'object',
  properties: {
    judgments: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          id: { type: 'string' },
          choice: { type: 'string', enum: ['A', 'B', 'tie'] },
        },
        required: ['id', 'choice'],
      },
    },
  },
  required: ['judgments'],
}

function prompt(k) {
  const f = `${BATCH_DIR}\\batch_${String(k).padStart(2, '0')}.json`
  return `You are a careful judge of how well a text continuation is constructed.

Read the file ${f} with the Read tool (read all of it). It is a JSON list of items. Each item has an "id", a "prompt" (the end of a passage) and two continuations "A" and "B" of that prompt.

All text is in the text8 format: lowercase letters and spaces only, no punctuation, numbers written out as words. Both continuations stop at a fixed length, possibly in the middle of a word; ignore that.

IMPORTANT: IGNORE SPELLING AND VOCABULARY. Some continuations contain misspelled or invented words. Mentally replace every such word with the closest real English word, and then judge ONLY:
1. Grammar: do the words form grammatical phrases and clauses?
2. Meaning: does the continuation make sense, and does it follow on from the prompt (same topic, sensible next statement)?
A continuation must NOT win merely because its words are spelled correctly or are more common.
Answer "A" or "B". Answer "tie" only if the two are genuinely equal on grammar and meaning.

Judge each item on its own: the items are unrelated and in random order. Do not run code, do not open any other file, do not search the web. Return exactly one judgment per item, copying each item's id exactly.`
}

phase('Judge')
const first = await parallel(
  Array.from({ length: N }, (_, k) => () =>
    agent(prompt(k), { label: `coh:${k}`, phase: 'Judge', schema: SCHEMA, model: 'haiku' })
      .then(r => ({ batch: k, judgments: (r && r.judgments) || [] }))
  )
)
phase('Retry')
const out = await parallel(
  first.map((r, k) => () => {
    if (r && r.judgments.length >= 72) return Promise.resolve({ ...r, retried: false })
    return agent(prompt(k), { label: `coh-retry:${k}`, phase: 'Retry', schema: SCHEMA, model: 'haiku' })
      .then(r2 => ({ batch: k, judgments: (r2 && r2.judgments) || [], retried: true,
                     first_attempt_count: r ? r.judgments.length : 0 }))
  })
)
log(`returned per batch: ${out.map(r => (r ? r.judgments.length : 0)).join(', ')}`)
return out
