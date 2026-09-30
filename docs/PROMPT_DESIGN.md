# Prompt design for report → label extraction

The prompt lives in `src/rsna_knee/labels/prompts.py`, the output schema in
`labels/schema.py`. This page explains the choices and how to improve them.

## Principles

1. **Explain the purpose, not only the task.** The prompt says the labels will
   train an image model that sees *only this exam's images*. That one sentence
   resolves a whole class of edge cases without listing them: "history of ACL
   reconstruction", "compared with prior MRI", "clinical suspicion of…". The
   model can reason from the goal.

2. **Define each label once, in data.** `LABEL_GUIDE` holds the definition and
   the boundary notes for each label. The system prompt is rendered from it,
   and a test checks that every label is covered. Edit one dict, and the
   prompt, schema and docs stay in sync.

3. **Spend words only where radiology language is ambiguous.** Boundary notes
   cover the cases that decide AUC: trace/physiologic effusion, intrasubstance
   meniscal signal vs. tear, degenerative subchondral edema vs. contusion,
   "tricompartmental OA", healed fractures, intact grafts. Everything else is
   left to the model's medical knowledge. Over-specifying makes current models
   worse, not better.

4. **Record, don't decide.** Output is `status` (5 certainty levels) + `grade` +
   `evidence`. The mapping to a 0–1 target is fitted on gold labels afterwards
   (`labels/targets.py`). The prompt never has to guess the competition's
   labelling convention, and changing that convention needs no LLM re-run.

5. **Quote before judging.** `evidence` comes before `status` in the schema: a
   verbatim phrase in the original language. This grounds the decision in the
   text, and it gives humans an audit trail for error analysis.

6. **Keep `absent` separate from `not_mentioned`.** Radiologists skip normal
   structures, and how much "not mentioned" implies "absent" varies by label.
   A missed fracture is rare, a skipped small Baker's cyst is common. The
   calibration learns this per label instead of the prompt guessing.

7. **Structured outputs, not "reply in JSON".** `output_config.format` with a
   strict JSON schema (enums, `additionalProperties: false`) guarantees
   parseable output. The code still validates on load, because cached files
   can be edited by hand.

8. **Stable prefix.** The system prompt is byte-identical for every report,
   with `cache_control` set. Only the `<report>` user turn varies. This keeps
   caching possible and makes any output difference attributable to the report.

## API choices

| Choice | Why |
|---|---|
| `claude-opus-5-5`, effort `medium` (explicit) | Multilingual clinical reading comprehension. `medium` is the model default. Sweep `low`/`high` on the gold studies and keep the cheapest one that holds AUC. |
| Adaptive thinking (default, not configured) | Helps with hedged or contradictory reports at no prompt cost. |
| **Batches API** for the bulk pass | 50% cheaper, no rate-limit handling. Results are keyed by `custom_id` (the study UID), never by position. |
| **Sync + `fallbacks="default"`** for stragglers | The Batches API rejects `fallbacks`. Refused or errored items are retried synchronously with server-side fallback, so they are not lost. |
| JSONL cache keyed by `PROMPT_VERSION` | Resumable runs. Bumping the version never mixes old and new outputs. |

## Improvement loop (do this before the bulk run)

```
extract --only-gold --mode sync  →  eval_labels  →  read label_disagreements.csv
        ▲                                                   │
        └──── edit LABEL_GUIDE boundary notes, bump PROMPT_VERSION ◄┘
```

- Hold out ~20 of the 58 gold studies and don't read their disagreements, so
  the prompt isn't overfitted to the studies you tune on. Report the final
  number on the held-out ones.
- Change one boundary note per iteration and keep it only if the cross-fitted
  AUC improves.
- When a disagreement comes from a *labelling convention* (e.g. gold marks
  trace effusion positive), don't change the prompt: the calibration already
  handles it. Change the prompt only when the *extraction* is wrong (misread,
  wrong compartment, missed negation).
- Stop when per-label AUC plateaus. Then run the bulk batch once.
