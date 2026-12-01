# Skill access and ablations

Training enables all five functional trees, shared tools and Graph associations.
The task category does not constrain where the Evolver may place a reusable skill.

The [frozen RSI evaluation](rsi.md) uses these masks:

| Stage | Trees | Test tasks |
|---|---|---|
| Acquire_i | Only S_i | S_i |
| Transfer_i | All except S_i | S_i |
| Composition | All | HardSet |

`three_d_rsi.rsi.access.visible_bundle` prunes nodes whose dependencies are not
available. This can exclude a shared tool that depends on a disabled tree. Graph
associations are filtered independently from executable dependencies. The saved
full bundle is immutable; only its visible view changes.

For separate mechanism ablations, the lower-level controller accepts
`disabled_trees`, `disabled_nodes`, `graph_enabled` and `expansion_hops` in
`skill_access`. The files in `examples/evaluation` demonstrate single-tree masks.
Graph removal does not prevent composition through directly retrieved skills or
shared dependencies. Use separate states for each condition and never select
memory versions using held-out scores.
