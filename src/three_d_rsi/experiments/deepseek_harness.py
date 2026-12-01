"""Actor-only official dsh session on the existing frozen RSI environment."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

PUBLIC_INSTRUCTION = (
    'Reconstruct the complete object or scene in all supplied RGB views using Blender Python. '
    'Use the calibrated cameras, meters, and the supplied world frame. Preserve dimensions, '
    'orientation, detail, materials and relative placement. One global XYZ translation is '
    'ignored by scoring; rotation, scale and per-object alignment are not fitted. '
    'Follow the detailed reconstruction requirements in the task prompt.'
)

PROMPT = """Reconstruct the supplied calibrated RGB task. Return only complete executable Python source as plain text; no Markdown fences or extra prose. Use Blender 5.0 Python (bpy). Supply complete, syntactically valid Python code. Build a standalone scene at frame 1, in meters (unit scale_length=1). Leave visible, finite, nonempty mesh geometry; convert procedural geometry to mesh or realize its instances. Use built-in/procedural materials with no external assets or add-ons. Keep distinct physical objects separately positioned; do not add a background plane absent from the reference.
The submitted Blender script must not render, modify render settings or compositing, create cameras/lights, access the network, or read host files. The evaluator saves prediction.blend and controls all cameras, lighting and rendering. The default execution budget is 1800 cumulative CPU seconds and 1800 wall seconds with 32 GiB memory; evaluated geometry must stay below 20 million triangles. The single-file limit, including prediction.blend, is 128 MiB; execution /work has 256 MiB and 1024 inodes, execution /tmp has 512 MiB and 4096 inodes. Execution limits are 256 open files, 64 processes and 512 threads. Artifact validation is separate (120 CPU/wall seconds, 32 GiB); geometry scoring has 1800 seconds, rendering 14400 seconds and total evaluation 21600 seconds.
Read /input/instruction.txt and /input/cameras.json, and inspect all public images listed in the cameras file. These are the task inputs. You may freely use the official harness's available native tools in your isolated workspace to solve the task. The public Blender 5.0 API manual is available read-only at /reference/blender-python/index.html (runtime Blender 5.0.1); consult it when useful. Image and geometry Python tools are preinstalled in /python-tools, with their guide at /reference/agent-tools/README.md. There is no Blender runtime, ground truth or evaluator inside this workspace. Your final Python code is executed and scored independently after this session. Return the complete code in the final message, not a file path. There is one scored submission per task, no score feedback or cross-task memory. Native tool calls are internal work within that session.
The session wall limit is 1800 seconds. You have at most 5 normal model API requests TOTAL for this task, including native tool interactions, shared across sessions and restarts. Submit your complete Python program by the fifth normal reply; do not spend the final turn on another tool call. All API, network, incomplete-stream and final-format failures share a separate maximum of 3 error retries (at most 4 failed attempts including the initial failure); they never reset the normal budget. Scoring infrastructure has at most 3 persistent attempts and reuses the original generated code.
FINAL OUTPUT CONTRACT (applies to the final assistant message):
Return ONLY the complete executable Python SOURCE as plain text. Do not use Markdown fences, JSON wrappers, prose, a plan, a file path, or a completion record.
Start directly with Python code, normally import bpy. Finish immediately after the last Python statement. Never append an opening or closing Markdown fence, a standalone triple quote, END marker, summary, or completion_record variable.
Use # comments rather than triple-quoted strings or docstrings. Do not wrap the program in a string. Ensure all quotes, brackets, indentation blocks and strings are closed.
Before submitting, check that the entire final source parses as Python. You may use a native standard-library ast.parse check on a workspace file if useful, within the SAME five normal requests. Do not execute Blender here. Submit the complete source in the final message even if you saved a workspace file.
A complete Python submission with an actual modeling or syntax defect is scored as submitted; no evaluator feedback or automatic code repair is provided. Never intentionally emit incomplete syntax to signal completion.
"""


def countdown(body, used, engine='claude'):
    assert engine == 'claude' and type(used) is int and 0 <= used < 5
    result = copy.deepcopy(body)
    current = used + 1
    notice = (
        f'[DIRECT_HARNESS_BUDGET] CURRENT NORMAL ROUND {current}/5. '
        f'AFTER THIS RESPONSE: {5-current} normal model rounds remain. '
        'This task permits at most 5 normal model requests across all sessions and restarts; '
        'native tool interactions and final code share the SAME budget. '
        'Errors have a separate maximum of 3 retries and never reset normal requests. '
        'No sixth normal request is sent upstream. 本题最多5次正常回复，错误另最多重试3次。 '
    )
    if current >= 3:
        notice += 'Finalize your complete reconstruction now; avoid optional exploration. '
    if current == 5:
        notice += 'FINAL SUBMISSION DEADLINE: return the complete executable Python source NOW. Tools are disabled on this final normal round. '
        result['tool_choice'] = {'type': 'none'}
    else:
        notice += 'Batch essential tool reads and return complete Python early when possible. '
    system = result.get('system', [])
    result['system'] = system+'\n'+notice if isinstance(system, str) else system+[{'type':'text','text':notice}]
    latest = result['messages'][-1]
    assert latest['role'] == 'user'
    content = latest.get('content', [])
    if isinstance(content, str):
        content = [{'type':'text','text':content}]
    latest['content'] = content+[{'type':'text','text':notice}]
    return result


def actor_session(payload, folder, public, adapter):
    import adapter as native_process
    import boot
    import guided_actor
    from config import NODE, MAX_TOKENS, patches
    from three_d_rsi.agent.runtime_config import bootstrap_env
    from three_d_rsi.rsi.store import write_new
    from native import accept_receipts
    source, work = folder/'input', folder/'work'
    source.mkdir(); work.mkdir()
    (source/'payload.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    (source/'patch.yml').write_text(json.dumps(patches()))
    for p in Path(public).iterdir():
        if p.is_file():
            shutil.copyfile(p, source/p.name)
    _, images = guided_actor.actor_input(payload, public)
    # Payload has no task ID, GT/family metadata, library, previous attempt or feedback.
    model={'instruction':payload['instruction'],'harness_limits':payload['harness_limits']}
    if payload.get('harness_format_feedback'):
        model['harness_format_feedback']=payload['harness_format_feedback']
    prompt = PROMPT+'\n\n'+json.dumps(model,ensure_ascii=False)
    (folder/'prompt.txt').write_text(prompt)
    argv = ['/agent/cli','/agent/dsh/node_modules/@deepseek-ai/dsh/lib/bin.js','headless',
            '--patch','/input/patch.yml','--json','--permission-mode','danger-full-access','--approval-policy','never','-']
    with tempfile.TemporaryDirectory(prefix='deepseek-direct-harness-') as temporary:
        tmp=Path(temporary); (tmp/'root').mkdir(); sock=tmp/'relay.sock'
        spec=dict(engine='deepseek',binary=str(NODE),package=boot.RUNTIME['harness_package'],
                  helpers={'node':str(NODE),'python3':str(Path(sys.executable).resolve())},companion=None,
                  input=str(source.resolve()),work=str(work.resolve()),relay=str(sock),argv=argv,memory_gib=8,
                  max_tokens=MAX_TOKENS,receipt_path=str((folder/'namespace_resources.json').resolve()))
        path=tmp/'spec.json'; path.write_text(json.dumps(spec))
        write_new(folder/'invocation.json',dict(argv=argv,model=boot.MODEL,harness=adapter.harness_identity,
                  actor_mode='direct_actor_only_no_library_no_learning',max_tokens=MAX_TOKENS))
        failure_root=folder.parent.parent
        with guided_actor.ActorRelay(sock,folder/'wire',images=images,base_url=adapter.base_url,api_key=adapter._api_key,
                 model=boot.MODEL,proxy=None,max_tokens=MAX_TOKENS,max_requests=14,timeout=900,
                 failure_budget=failure_root/'upstream_failure_budget.json',failure_limit=4) as relay:
            command=['/usr/bin/unshare','--user','--map-root-user','--mount','--pid','--fork','--kill-child=SIGKILL',
                     '--net','--ipc','--uts',sys.executable,str(boot.HERE/'namespace.py'),str(tmp/'root'),str(path)]
            write_new(folder/'namespace_spec.json',spec)
            with (folder/'events.jsonl').open('wb') as stdout,(folder/'stderr.log').open('wb') as stderr:
                child=native_process.subprocess.Popen(command,stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,
                         env=bootstrap_env(),start_new_session=True,close_fds=True)
                try:
                    child.communicate(prompt.encode(),timeout=1800)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL); child.wait()
                    raise TimeoutError('Official dsh Actor session wall limit')
            write_new(folder/'process.json',{'returncode':child.returncode})
            receipts=relay.receipts()
        from rsi_verified_final import accept_saved_final
        recovered=accept_saved_final(folder)
        if recovered is not None:
            return recovered
        if child.returncode:
            raise RuntimeError('Official dsh Actor failed; original events retained')
        accept_receipts(receipts)
        return guided_actor.parse_code(folder/'events.jsonl')


def install():
    import boot, config, adapter, native, guided_actor, frozen_budget, frozen_cli
    # Keep the proven persistent retry/identity/stream guard, but never run its
    # Workflow, Attempt, retrieval, registry or learned-artifact entrypoints.
    frozen_cli.configure()
    import frozen_integrated
    guided_actor.attach=frozen_integrated.attach
    guided_actor.actor_session=actor_session
    frozen_budget.body_with_notice=countdown
    config.SESSION_SECONDS=adapter.SESSION_SECONDS=1800
    previous=native.BatchAdapter.__init__
    def init(self,*args,**kwargs):
        previous(self,*args,**kwargs)
        self.harness_identity.update(experiment='deepseek-direct-harness-1000-v1',
            learning_enabled=False,skill_library=False,separate_evolver=False,session_wall_seconds=1800,
            task_workers=8,scoring_workers=4,last_normal_turn_tools=False)
    native.BatchAdapter.__init__=init
