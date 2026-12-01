"""Test-only single Actor loop: browse masked memory and generate within five turns."""
import ast
import contextvars
import copy
import inspect
import json
from pathlib import Path
import textwrap
import threading

LIBRARY=contextvars.ContextVar('actor_visible_library')
INDEX_LOCK=threading.RLock()

def index_visible(library,bundle):
    with INDEX_LOCK:library.index_skills(bundle)

def attach(body,images):
    body=copy.deepcopy(body)
    # Preserve native tools on all five rounds; the budget blocks round six.
    users=[m for m in body['messages'] if m.get('role')=='user']
    if not users:raise ValueError('Missing user message')
    first=users[0]
    if isinstance(first.get('content'),str):first['content']=[dict(type='text',text=first['content'])]
    first['content']+=images
    from rsi_transport import promote_tool_images
    return promote_tool_images(body)

def full_context(bundle):
    nodes={**bundle['skills'],**bundle['tools']};ordered=[];seen=set()
    def include(key):
        if key in seen:return
        seen.add(key)
        for dep in nodes[key].get('dependencies',[]):include(dep)
        ordered.append(key)
    for key in sorted(nodes):include(key)
    return dict(domains={k:v for k,v in bundle['skills'].items() if k in {'S1','S2','S3','S4','S5'}},
        selected=[],execution_order=ordered,skills=bundle['skills'],tools=bundle['tools'],edges=bundle['edges'],
        invocation_evidence='enabled code availability only; actual use is not instrumented')

def method_source(path,classname,name):
    text=Path(path).read_text();tree=ast.parse(text)
    node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==classname) if classname else tree
    function=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name==name)
    return textwrap.dedent('\n'.join(text.splitlines()[function.lineno-1:function.end_lineno]))

def install(attempt,native,workflow,protocol):
    import boot,guided_actor,memory
    from three_d_rsi.rsi.store import digest
    from three_d_rsi.rsi.campaign import frozen
    from three_d_rsi.rsi.access import visible_bundle
    from three_d_rsi.rsi.runtime import materialize_context

    source=method_source(boot.HERE/'attempt.py','Attempt','episode')
    begin=source.index("    payload=dict(stage='retrieve'")
    end=source.index('    previous=None',begin)
    source=source[:begin]+'''    selected=context(bundle,[])
    selected['domains']={k:v for k,v in selected['domains'].items() if k in bundle['skills']}
    selected.update(catalog=memory.catalog(bundle),graph=bundle['edges'],
        library_root='/input/library',enabled_trees=sorted(set(bundle['skills']) & {'S1','S2','S3','S4','S5'}))
    selection=dict(guidance='Choose relevant skills yourself in this same five-request Actor session. Read only useful nodes; return code.')
    frozen(folder/'retrieval.json',dict(bundle=bundle_id,mode='actor-integrated',
        separate_retrieval_calls=0,actor_normal_limit=5,visible_nodes=len(bundle['skills'])+len(bundle['tools']),
        invocation_evidence='native read tools and enabled memory only; use not instrumented'))
'''+source[end:]
    source=source.replace('bundle=self.registry.get(bundle_id);','bundle=LIBRARY.get();')
    source=source.replace('self.library.index_skills(bundle)','index_visible(self.library,bundle)')
    source=source.replace('materialize_context(inp,selected)','materialize_enabled(inp,bundle)')
    namespace=dict(attempt.__dict__,LIBRARY=LIBRARY,memory=memory,index_visible=index_visible,
        materialize_enabled=lambda inp,bundle:materialize_context(inp,full_context(bundle)))
    exec(compile(source,__file__+':episode','exec'),namespace)
    episode=namespace['episode']
    def integrated_episode(self,task,*args,**kwargs):
        assert task['split']=='test','Integrated entry is evaluation-only'
        bundle,_=visible_bundle(self.registry.get(args[1] if len(args)>1 else kwargs['bundle_id']),self.config['skill_access'])
        token=LIBRARY.set(bundle)
        try:return episode(self,task,*args,**kwargs)
        finally:LIBRARY.reset(token)
    attempt.Attempt.episode=integrated_episode

    guided_actor.attach=attach
    source=method_source(boot.GUIDED/'guided_actor.py',None,'actor_session')
    begin=source.index("    prompt=('Reconstruct")
    end=source.index('    argv=',begin)
    source=source[:begin]+'''    bundle=LIBRARY.get()
    memory.export(bundle,source/'library')
    materialize_context(source,full_context(bundle))
    model['harness_limits']=dict(model.get('harness_limits',{}), actor_normal_rounds=5, actor_error_retries=3, rounds_include_retrieval_tools_and_final_submission=True, sixth_normal_request_allowed=False)
    prompt=('MAXIMUM 5 NORMAL ROUNDS TOTAL (本题最多5轮). There is NO sixth normal round. '
        'Reconstruct the object or scene from the supplied calibrated RGB images using Blender 5.0.1 Python. '
        'Finish early when possible; batch essential skill reads in round 1, construct the scene next, '
        'and submit complete code by round 5. Tool-only responses consume a normal round. '
        'Tools remain available in round 5, but tool results would need a further model round '
        'that is unavailable. Do not spend the final response on optional analysis. '
        'FINAL RESPONSE FORMAT (mandatory): return only the complete executable Blender Python source. '
        'Your final reply is executed directly as a .py file. Do not include Markdown/code fences, '
        'introductory or explanatory prose, JSON wrappers, summaries, file paths, DSML tags or tool calls. '
        'Finish all tool use before the final reply. Never return a tool call as your final answer. '
        'You have at most 5 normal model API '
        'requests for this task, including all skill retrieval and tool interactions, shared across sessions and restarts. '
        'There is no separate Evolver or planner. Choose applicable skills yourself. The supplied catalog contains '
        'Tree parent pointers and Graph associations. Batch-read only relevant complete nodes from '
        '/input/library/nodes/<id>.json and their code dependencies, preferably in one tool call. '
        'The same enabled code is available in /input/skills/<id>.py for your final code to import. '
        'Associations are not executable prerequisites. The enabled Library is frozen and read-only. '
        'Do not install packages, run Blender, render previews or learn from evaluation feedback. '
        'The Blender API manual is available at /reference/blender-python. Error retries use a separate '
        'maximum of 3; do not reopen the normal budget. Return complete code by the fifth normal reply.\\n\\n'
        +json.dumps(model,ensure_ascii=False))
'''+source[end:]
    source=source.replace('failure_limit=6','failure_limit=4')
    source=source.replace("if not receipts or any(not r.get('terminal') or not r.get('identity_verified') for r in receipts):\n        raise ValueError('Incomplete generation or wrong model')",'accept_actor_receipts(receipts)')
    namespace=dict(guided_actor.__dict__,LIBRARY=LIBRARY,memory=memory,materialize_context=materialize_context,
        full_context=full_context,accept_actor_receipts=native.accept_receipts)
    exec(compile(source,__file__+':actor_session','exec'),namespace)
    # Resolve the current bounded ActorRelay at call time: adapters install it at init.
    session=namespace['actor_session']
    def actor_session(*args,**kwargs):
        namespace['ActorRelay']=guided_actor.ActorRelay
        return session(*args,**kwargs)
    guided_actor.actor_session=actor_session
    protocol.install_workflow(workflow,__import__('three_d_rsi.rsi.store',fromlist=['read']).read(__import__('launch').partition_path()))
