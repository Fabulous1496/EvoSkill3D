# Actor and Evolver harness contracts

The harness owns serialization, isolation, immutable evidence and resource accounting. Evolver owns the content of skills and tools, graph associations, timing of training updates and evidence-based adoption. Format examples are not required learning choices.

## Proposal representation

- Node identifiers and references match `[a-zA-Z0-9_-]{1,100}`; dots and spaces are invalid. Renaming requires consistent changes to skill IDs, dependencies, parents and edge endpoints.
- A graph edge is exactly `{"endpoints":["node_a","node_b"],"weight":0.8,"provenance_refs":["content_prior"]}`. The two nodes must be distinct and exist after the patch. `source`/`target` are not accepted aliases. Weight is a finite number in [0,1]. Only the controller adds node-version hashes.
- A tool is keyed by its ID and contains exactly `code` and `dependencies`. Code is valid Python after JSON decoding. Encode newlines once. Dependencies are existing or newly proposed node IDs.
- Skills contain exactly `skill_id`, `home_library`, `parent_id`, `kind`, `title`, `method`, `conditions`, `counterexamples`, `code`, `dependencies`, `evidence_refs`. `kind` is `skill`, the home library is S1–S5 and the parent belongs to that same tree. Fixed category roots cannot be edited.
- Skill evidence uses supplied Train experience hashes. Graph provenance uses supplied experience hashes or `content_prior`. Do not invent evidence, alter evaluator settings or interpret format feedback as a measured improvement.

## Actor response and automatic recovery (v1.5.3)

Actor must return exactly `code` (nonempty Python source string), `used_skills`
(array of visible skill/tool IDs, or `[]`) and `summary` (short string). JSON must
decode once to executable source with actual newlines. Code-only objects, missing
metadata and double-escaped line separators are rejected before execution.

The harness retains the rejected attempt and supplies `harness_format_feedback` to
up to two correction requests. Already valid Python code must remain byte-identical;
this is not code-quality optimization. Each request has its own `retries/NN`
directory, cost and budget reservation. Rejection journals bind input/response
hashes, survive restart and cannot be reset by resubmitting a Slurm job.

An exhausted Actor format response becomes an explicit failed modeling attempt;
later dev/Test episodes continue. It does not become a successful empty model.
Train's three-round limit and dev/Test's one executed submission remain unchanged;
all extra formatting calls count against the campaign's shared call budget.
Exhausted Planner/Evolver/management/selection protocols retain state for review.
Registry proposal validation errors are sent back to Evolver; the harness does
not rewrite proposals or decide adoption.

Pre-stream connection errors, empty HTTP 429/503 and explicit provider rate-limit
rejections share the three-attempt ceiling with format corrections, using 2/4-second
backoff. A saved terminal SSE response is recovered without rebilling. Ambiguous
streams, wrong-model responses and safety refusals are not automatically replayed.

## Historical v1.5.1 manual continuation

The v1.5.1 controller required manual continuation. For old frozen experiments,
an operator may supply a fresh management input containing harness feedback when explicitly authorized:

1. Confirm the failed worker is stopped and acquire campaign/controller locks. Snapshot hashes of the state and frozen tools.
2. Preserve the rejected request directory byte-for-byte at an archive path inside the same campaign. Preserve the old reservation record; rebind the accounted reservation to that archived directory under its canonical path hash so its cost is counted once. A new active request must receive a separate reservation and count against the unchanged budget.
3. Preserve the old payload and model response. The new payload may include the old proposal and a `tool_result` identifying the harness, the exact invalid fields and schema expectations. Let Evolver decide the corrected proposal; do not manually transform its code, links or learning decisions.
4. A source/prompt update needs a documented identity migration. Keep the original identity, record both commit/source fingerprints and change only the source fingerprint. Model, configuration, runtime, official split and already frozen per-task protocols remain identical.
5. Resume from the completed training summary. Do not rerun completed predictions or scores. Do not automatically retry an uncertain or incomplete paid API attempt.

This procedure is a deployment operation, not permission to bypass the registry, accept structurally invalid candidates or use Test results for training. All adaptation requests, including unsuccessful ones, remain in the campaign token/call ledger.
