export const meta = {
  name: 'memcore-blind-judge',
  description: 'PR-2026-11-14-01: blind A/B judging of text continuations (10 Haiku judges, each reads one batch file)',
  phases: [
    { title: 'Judge', detail: 'one Haiku judge per batch file; blinded, order-swapped items' },
    { title: 'Retry', detail: 'a batch with <90% of its ids returned is re-judged once by a fresh agent' },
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
  return `You are a careful judge of English text quality.

Read the file ${f} with the Read tool (read all of it). It is a JSON list of items. Each item has an "id", a "prompt" (the end of a passage) and two continuations "A" and "B" of that prompt.

All text is in the text8 format: lowercase letters and spaces only, no punctuation, no capital letters, numbers written out as words (for example "one nine eight four"). Both continuations stop at a fixed length, possibly in the middle of a word; ignore that.

For EVERY item, decide which continuation is better written English text. Judge, in this order of importance:
1. Does it use real English words?
2. Are its word sequences grammatical?
3. Does it read like a sensible continuation of the prompt (a plausible topic, locally meaningful)?
Do not reward length or rare words for their own sake. Do not penalise the missing punctuation, the lowercase, or the cut at the end.
Answer "A" or "B". Answer "tie" only if the two are genuinely equal in quality.

Judge each item on its own: the items are unrelated and in random order. Do not run code, do not open any other file, do not search the web. Return exactly one judgment per item, copying each item's id exactly.`
}

phase('Judge')
const first = await parallel(
  Array.from({ length: N }, (_, k) => () =>
    agent(prompt(k), { label: `judge:${k}`, phase: 'Judge', schema: SCHEMA, model: 'haiku' })
      .then(r => ({ batch: k, judgments: (r && r.judgments) || [] }))
  )
)

// ids expected per batch are not known to the script (the files are read by the judges); the
// orchestrator checks coverage after the run. Here: re-judge once any batch that returned < 72 of 80.
phase('Retry')
const out = await parallel(
  first.map((r, k) => () => {
    if (r && r.judgments.length >= 72) return Promise.resolve({ ...r, retried: false })
    return agent(prompt(k), { label: `retry:${k}`, phase: 'Retry', schema: SCHEMA, model: 'haiku' })
      .then(r2 => ({ batch: k, judgments: (r2 && r2.judgments) || [], retried: true,
                     first_attempt_count: r ? r.judgments.length : 0 }))
  })
)
log(`returned per batch: ${out.map(r => (r ? r.judgments.length : 0)).join(', ')}`)
return out
