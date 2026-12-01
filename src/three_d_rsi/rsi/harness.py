"""Model-visible limits and bounded views; immutable evidence is never truncated."""
import copy
from .store import encoded

def limits(config, role='actor', max_output_tokens=None):
    from . import reliability
    return dict(revision='harness-limits-2', role=role,
        execution=dict(cpu_seconds=config['actor_timeout_seconds'],wall_seconds=config['actor_timeout_seconds'],
            memory_gib=config['sandbox_memory_gb'],single_file_mib=128,work_mib=256,tmp_mib=512,
            work_inodes=1024,tmp_inodes=4096,open_files=256,processes=64,threads=512,max_triangles=20000000),
        artifact_validation=dict(cpu_seconds=120,wall_seconds=120,memory_gib=config['sandbox_memory_gb'],
                                 separate_from_actor_budget=True,autoexec=False),
        evaluation=dict(geometry_seconds=config['geometry_timeout_seconds'],render_seconds=config['render_timeout_seconds'],
            total_wall_seconds=config['evaluator_timeout_seconds']),
        output=dict(actor_code_chars=200000,summary_chars=16000,used_skill_ids=64,queries=8,query_chars=500,
            feedback_chars=16000,lesson_chars=16000,api_max_output_tokens=max_output_tokens),
        management=dict(payload_utf8_bytes=config['max_context_chars'],recall_query_chars=2000,
            skill_nodes=2000,tool_nodes=1000,edges=20000,node_id_chars=100,node_code_chars=100000,
            skill_text_field_chars=16000,analysis_code_chars=50000,inspect_page_nodes=20,inspect_chunk_chars=2000),
        analysis=dict(cpu_seconds=30,wall_seconds=30,memory_gib=2,single_file_mib=8,work_mib=16,result_file_mib=2,visible_result_bytes=8000),
        preview=dict(batches_per_round=1,images_per_round=2,width=512,height=512,wall_seconds=120,zoom_range=[0.5,2]),
        learning=dict(train_attempts_including_initial=config['training_rounds_per_asset'],test_attempts=1,
            role_calls=config['max_role_calls'],test_role_calls=config['max_test_role_calls'],run_active_seconds=config['max_run_seconds']),
        retries=dict(format_attempts=reliability.FORMAT_ATTEMPTS,transport_attempts=reliability.TRANSPORT_ATTEMPTS,
            transport_cooldown_seconds=list(reliability.TRANSPORT_DELAYS),partial_streams_retried=False))

def compact_bundle(bundle):
    view={k:copy.deepcopy(v) for k,v in bundle.items() if k not in ('skills','tools','edges')}
    view.update(skills={},tools={},edges=[])
    for field in ('skills','tools'):
        for key in sorted(bundle[field])[:20]:
            node=bundle[field][key]
            view[field][key]={k:(v[:128] if isinstance(v,str) else v[:8] if isinstance(v,list) else v)
                              for k,v in node.items() if k!='code'}
            view[field][key]['code']=''
    return view

def fit_management(payload, maximum):
    """Fit a disclosed preview, keeping at least one experience when provided."""
    result=copy.deepcopy(payload)
    original=result['bundle']
    info=dict(partial=False,original_bundle_bytes=len(encoded(original)),
        counts={k:len(original[k]) for k in ('skills','tools','edges')},
        experience_count=len(result['experiences']),experience_previews_shortened=False,
        note='Full records remain immutable. Omitted nodes/edges are not absent. Use inspect_bundle for catalog pages or full JSON chunks; omit proposal.edges to retain existing edges.')
    result['context_view']=info
    # Reserve room for current evidence even after the library has grown large.
    if len(encoded(original))>maximum*0.65:
        result['bundle']=compact_bundle(original);info['partial']=True
    for width in (2000,1000,500,128,0):
        if len(encoded(result))+100<=maximum:break
        for item in result['experiences'].values():
            for key in ('code_excerpt','lesson','feedback'):
                if isinstance(item.get(key),str) and len(item[key])>width:
                    item[key]=item[key][:width];item[key+'_truncated']=True
        info['experience_previews_shortened']=True
    if len(encoded(result))+100>maximum and not info['partial']:
        result['bundle']=compact_bundle(original);info['partial']=True
    if len(encoded(result))+100>maximum and result.get('tool_result') is not None:
        result['tool_result']=dict(status='result_omitted_for_context',note='Request a smaller inspect_bundle chunk or smaller analysis result.')
    while len(encoded(result))+100>maximum and len(result['experiences'])>1:
        result['experiences'].pop(next(reversed(result['experiences'])))
    if len(encoded(result))+100>maximum:
        raise ValueError('Context budget cannot fit the fixed harness contract and minimum evidence')
    info['payload_utf8_bytes']=len(encoded(result))+40
    # Record the exact final byte count (the number's digit count can change).
    for _ in range(3):info['payload_utf8_bytes']=len(encoded(result))
    assert len(encoded(result))<=maximum
    return result

def inspect_bundle(bundle, answer):
    """Only the access-filtered view is inspectable; offsets count Unicode characters."""
    node_id=answer.get('node_id');offset=answer.get('offset',0)
    if type(offset) is not int or offset<0:raise ValueError('Invalid inspection offset')
    if node_id is not None:
        if not isinstance(node_id,str) or node_id not in {**bundle['skills'],**bundle['tools']}:raise ValueError('Unknown or blocked node')
        value={**bundle['skills'],**bundle['tools']}[node_id]
        text=encoded(value).decode();chunk=text[offset:offset+2000]
        return dict(node_id=node_id,json_chunk=chunk,offset=offset,next_offset=offset+len(chunk) if offset+len(chunk)<len(text) else None,total_chars=len(text))
    section=answer.get('section','skills')
    if section not in ('skills','tools','edges'):raise ValueError('Invalid catalog section')
    if section=='edges':
        # Large provenance arrays are served as JSON chunks too.
        text=encoded(bundle['edges']).decode();chunk=text[offset:offset+2000]
        return dict(section=section,json_chunk=chunk,offset=offset,next_offset=offset+len(chunk) if offset+len(chunk)<len(text) else None,total_chars=len(text))
    query=answer.get('query','')
    if not isinstance(query,str) or len(query)>2000:raise ValueError('Invalid catalog query')
    keys=[key for key in sorted(bundle[section]) if query.lower() in (key+' '+str(bundle[section][key].get('title',''))).lower()]
    page=keys[offset:offset+20]
    return dict(section=section,node_ids=page,total=len(keys),next_offset=offset+len(page) if offset+len(page)<len(keys) else None)
