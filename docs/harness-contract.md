# Actor and Evolver contracts

The controller owns serialization, execution isolation, request limits and
scoring. The Evolver chooses skill content, Tree organization, Graph associations
and which eligible training tasks to retry.

## Submissions

Direct models return one complete Python code block with no prose. The
DeepSeek/Kimi native Harnesses and Codex RSI return complete executable Python as
their final message. Codex/Claude Harness baselines use the native adapter's
structured response: `code`, `used_skills` and `summary`. The host normalizes only
supported serialization wrappers; it does not repair modeling logic.

Each submitted program runs in an independent namespace. The model sees public
images and calibration, plus the explicitly enabled memory when RSI is active.
Private GT, evaluator code, host credentials and arbitrary host files are not
mounted. Code execution, artifact validation and numeric scoring have separate
resource limits. A scoring recovery reuses the same saved submission.

## Memory proposals

* Node IDs match `[a-zA-Z0-9_-]{1,100}`. Renaming requires consistent updates to
  dependencies, parents and edge endpoints.
* Skills have `skill_id`, `home_library`, `parent_id`, `kind`, `title`, `method`,
  `conditions`, `counterexamples`, `code`, `dependencies` and `evidence_refs`.
  `home_library` is S1–S5; a Tree parent belongs to the same domain. Roots are fixed.
* Tools map IDs to `{code, dependencies}`. Code must parse after one JSON decode.
* Graph edges have `endpoints`, `weight` and `provenance_refs`. Endpoints are two
  distinct existing nodes; weight lies in [0,1]. The controller binds versions.
* Skill evidence references actual Train experiences. Edge provenance uses Train
  references or explicit `content_prior`. Test evidence cannot update memory.

Structural rejection is format feedback, not a quality measurement. The Evolver
may correct its proposal or choose no update. Request reservations and failures
persist across restarts. Exact per-role limits are in the [RSI protocol](rsi.md).
