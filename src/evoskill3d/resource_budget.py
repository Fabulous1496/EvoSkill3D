"""Extended evaluation resource profile; numerical metrics are independent of budgets."""
PROFILE = 'extended-evaluation-1'
ACTOR_SECONDS = 1800
GEOMETRY_SECONDS = 1800
RENDER_SECONDS = 14400
EVALUATOR_SECONDS = 21600
MEMORY_GIB = 32

def receipt(actor_seconds=ACTOR_SECONDS, geometry_seconds=GEOMETRY_SECONDS,
            render_seconds=RENDER_SECONDS, evaluator_seconds=EVALUATOR_SECONDS,
            memory_gib=MEMORY_GIB):
    return dict(profile=PROFILE, actor_cpu_and_wall_seconds=actor_seconds,
                geometry_cpu_and_wall_seconds=geometry_seconds,
                render_cpu_and_wall_seconds=render_seconds,
                evaluator_wall_seconds=evaluator_seconds, sandbox_memory_gib=memory_gib,
                cpu_semantics='Cumulative CPU seconds across threads/processes; separate equal wall limit')
