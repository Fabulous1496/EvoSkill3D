# RSI protocol

`evoskill3d train/test` use `configs/batch-rsi.train100-test900.json`. Index SHA256,
IDs, families and GT geometry are checked. Train has 100 tasks (20 per S1–S5); Test
has 900 tasks, including 132 HardSet tasks. Train/Test families are disjoint.
Human task labels never enter model payloads.

## Training

Train runs 20 batches of five. Each task has at most three scored attempts,
including its initial Actor output. The Evolver reviews actual code, public
images, logs and numeric feedback, chooses eligible tasks to retry, and can update
the Library, Tree parents, executable dependencies and Graph associations. The
final review cannot initiate another retry. Results use the last attempted
prediction, not oracle best-of-three selection.

Codex's code-only training Actor has one normal reply and six bounded failure
attempts. The Evolver has at most 24 normal requests per session, 32,768 output
tokens, 1,200 seconds and six bounded sessions. Its context window is 196,608
tokens with compaction at 108,134. Each Codex review can choose up to five eligible
retry tasks. The first real wave/review must pass before bulk admission.

DeepSeek uses the official dsh Evolver and code-only Actor with the same
five-task/three-attempt structure. The first-round protocol permits up to two
retry tasks after the first review. Set `retry_tasks_per_batch` explicitly for a
distinct experiment. No held-out quality threshold or Test feedback is used for
publication. Structural validation checks evidence references, Tree/dependency
consistency and memory size. Empty proposals remain valid when evidence is weak.

Memory bundles are immutable and versioned. Graph edges are associations, not
executable prerequisites. Training freezes `exports/B_post.json`. Learned memory
is a training output and is not bundled with the source release.

## Frozen evaluation

Use a separate Test state with `library_bundle`. The Actor browses enabled memory
within the same request budget as code generation. There is no separate paid
retrieval stage. Read-only code lives under `/input/skills`; catalogs, full nodes,
Tree and Graph live under `/input/library`. Availability and declared IDs alone
do not prove actual skill use; native tool trajectories are retained.

* **Acquire:** each S_i Test subset, enabling only its S_i tree.
* **Transfer:** the same subset, disabling its S_i tree.
* **Composition:** HardSet, enabling all trees.

Acquire and Transfer each have 768 tasks; Composition has 132: 1,668 runs over 900
unique Test tasks. Masks apply to discovery, exported nodes, validation and code
with dependency checks. Stored full bundles remain unchanged.

Codex Test allows eight normal requests plus two error retries; DeepSeek Test
allows five normal requests plus three error retries. Counts persist across
sessions and restarts. Native tool work, memory reads and final submission share
the normal budget. No Test feedback, training experience writes or memory updates
are permitted. Actual API pilots count in these totals and gate bulk admission.

Lower-level `rsi-run`, `rsi-learn`, `rsi-agent` and `rsi-batch` preserve earlier
development APIs with distinct splits/budgets.
