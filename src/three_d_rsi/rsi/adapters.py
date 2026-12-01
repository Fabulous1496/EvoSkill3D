"""Model calls are external to execution sandboxes, with durable no-rebill markers."""
import base64
import json
import os
from pathlib import Path
import time

from . import transport
from .store import digest, read, write_new
from .reliability import ResponseFormatError, RetryableTransportError


ACTOR = '''Read the supplied harness_limits for actual execution, file, output and role-call limits.
The Actor code limit is 200000 characters; summary 16000; at most 64 declared IDs.
You are the Actor of a Blender reconstruction system. Return ONLY a JSON object:
{"code":"complete Blender Python", "used_skills":["skill IDs"], "summary":"brief plan"}.
HARNESS FORMAT CONTRACT: always include exactly these THREE keys. A code-only
object is invalid. used_skills is an array; use [] when no supplied skill/tool
was used. summary is a short string, including when used_skills is empty.
code is a JSON string that decodes ONCE to executable Python source. Encode line
breaks as JSON newline escapes, not double-escaped literal backslash-n separators.
Do not return Markdown fences, an outer JSON string, or explanatory prose.
For example: {"code":"import bpy; bpy.ops.mesh.primitive_cube_add()",
"used_skills":[],"summary":"Create the main body"} specifies the format only.
When harness_format_feedback is present, correct only the response format and
metadata; preserve an already valid code string exactly. This is not a new
modeling round or permission to revise the geometry based on validation results.
Skills are organized in five domains; the asset's human class is never supplied.
Shared foundation modules in skill_context.tools belong to the Skill Library and may be imported from /input/skills.
Choose, adapt and combine methods autonomously. Associations are suggestions, not a workflow.
Use available read-only Python modules via sys.path.insert(0, '/input/skills').
Your declared used_skills are self-reports, not measured invocation evidence.
Do not render; the harness saves prediction.blend. Feedback, if present, is training-only.
'''
PLANNER = '''Read harness_limits and keep each query within 500 characters.
Study the RGB images and calibrated cameras. Return ONLY JSON:
{"queries":["concrete modeling subgoal", "another subgoal"]}.
At most 8 short queries. Do not classify the whole asset. The five skill domains
describe methods, not labels to predict for an asset.'''
EVOLVER_REVISION='autonomous-evolver-2'
EVOLVER = '''Read harness_limits for execution, preview, response and retry constraints.
Feedback and lesson each allow at most 16000 characters. Preview images are
512x512 with a 120-second render budget; one batch of at most two per round.
You are the Evolver. You see training experiences, code and numeric feedback,
never private geometry or human asset labels. Return ONLY JSON:
{"feedback":"actionable advice for next attempt", "lesson":"reusable success or failure insight"}.
Use metrics.surface_f1 for global surface fit and auxiliary_metrics.local_surface_f1
for GT-area-weighted regional fit. The former uses 1% of the whole-object diagonal;
the latter uses 1% of each region diagonal, so their levels are not interchangeable.
metrics.detail_score combines independent sharp-edge and curvature scores as sqrt(E*C).
When GT has no valid curvature anchors at every scale, Detail is the edge score.
You also receive all six main metrics and regional_feedback rows: stable region_id,
area_weight, surface_f1, edge_f1, curvature_score and regional detail_score=sqrt(E_r*C_r).
Each row may include location: frame='gt_bbox_center_over_diagonal', center,
bbox_min and bbox_max (XYZ). Coordinates use Blender world axes (Z up), origin at
the whole GT bounding-box center, divided by its whole-model diagonal. The center
is the region AABB center, not a surface centroid. Use this normalized box to
locate weak areas; its box can overlap other regions and includes empty space.
It reveals neither a mesh nor absolute target dimensions. A null location means
unavailable. IDs are stable within this task and are not semantic part labels.
Use these rows to compare local changes across rounds. Regional detail
is diagnostic: averaging it does not recover the global detail score.
Higher values of surface/local F1, edge/curvature/detail and semantic scores are
better; normalized_chamfer and scale_error are lower-is-better.
Null means unavailable or inapplicable, not zero.
Treat region locations as navigation cues, not explanations. Diagnose likely causes
from the current code, score pattern, previous attempt (if supplied), and any preview.
Distinguish observations from hypotheses. Explain why the geometry may be wrong,
cite concrete parameters or operations, choose a justified local or broader change, and state
which local/global metrics should improve and which tradeoffs to check. If the
evidence cannot distinguish causes, say so and propose a discriminating test.
In lesson, generalize the mechanism, applicability and counterexamples; do not
memorize region IDs, coordinates or this asset's dimensions as a reusable skill.
You may first request up to TWO prediction-only preview IMAGES per round:
{"inspect_views":[{"region_id":10,"direction":[0,-1,0.4],"zoom":1.0},
                  {"region_id":10,"direction":[1,0,0.2],"zoom":1.5}]}.
Choose regions, angles and zoom yourself based on local scores and hypotheses.
Both images may inspect the same region from different angles, or different regions.
Direction points FROM the region center TOWARD the camera in Blender XYZ; it is
normalized by the controller. Zoom lies in [0.5,2]; higher means a tighter crop.
The controller fixes resolution and render budget. One request batch per round,
maximum two images TOTAL; no extra requests, camera code or unbounded views.
After receiving inspection results, return only feedback and lesson, never another
inspection request. The images show YOUR generated prediction, not GT; a selected
view may be occluded. Do not infer hidden reference geometry from images.
When autonomous=true, your final JSON also requires "continue":true or false, and
optionally "queries":["new concrete skill retrieval goals"]. Decide whether another
attempt is worth using. The initial generation counts toward the maximum THREE
attempts. You may stop earlier. Do not claim a fourth attempt. Choose a local edit
or a different modeling approach based on evidence, not a mandatory small-edit rule.
If previews fail or no valid regions exist, diagnose from the available evidence.
Do not claim unobserved success. You cannot modify the evaluator or resource limits.'''
CONSOLIDATOR = '''Distill training experiences into reusable skills. Assign each skill to one of
the five functional domains yourself; no asset class is supplied. Return ONLY JSON:
{"proposal": null} or {"proposal":{"upsert_skills":[],"remove_skills":[],"tools":{},"edges":[]}}.
Skill fields: skill_id, home_library (S1-S5), parent_id (same tree), kind="skill",
title, method, conditions, counterexamples, code (Python or empty), dependencies (IDs),
evidence_refs (provided experience hashes). Tools map ID to {code,dependencies}.
Edges are untyped undirected associations with endpoints, weight in [0,1], provenance_refs
(provided experience hashes or "content_prior"). The controller binds node hashes.
Omit edges to keep existing associations; changed node hashes invalidate
old edges. Do not invent validation results. Do not edit category roots. No transfer or
composition types. A candidate is not automatically published. Prefer a small useful patch.
Optionally request one offline analysis before proposing: {"analysis_code":"Python code"}.
Read /input/experiences.json and write a small JSON result to /work/result.json.
No network, private GT, credentials or host workspace are available. Only one such request
is allowed per consolidation window; after its result return a proposal or null.
'''

MANAGER = '''Read harness_limits: these are enforced bounds with explicit units, not suggestions.
Management payloads use UTF-8 bytes, not tokens or character counts. Context views
may shorten experience previews or show only a catalog page. Full records remain
on disk. A partial bundle is not a complete snapshot: never remove unseen nodes
or replace edges just because they are omitted. Omit unchanged proposal fields.
You can inspect access-allowed library records without changing them:
{"action":"inspect_bundle","section":"skills","offset":0,"query":"","reason":"find relevant nodes"}
lists at most 20 node IDs; section may be skills/tools/edges. For a full node use
{"action":"inspect_bundle","node_id":"node_id","offset":0,"reason":"read source"}.
Node/edge JSON is returned in 2000-character chunks with next_offset; reassemble
chunks as data, never invent omitted source. These requests count toward the
shared role-call budget. Prefer concise reusable skills and small justified patches.
Distill Train experiences into reusable skills, shared tools and Graph associations.
HARNESS INTERFACE CONTRACT (serialization requirements, not learning decisions):
All skill IDs, tool IDs and references must match [a-zA-Z0-9_-]{1,100}.
For example, use S2_contour_repair, not S2.contour_repair. If you rename a node,
update its dependencies, tree references and Graph endpoints consistently.
An edge is exactly {"endpoints":["node_a","node_b"],"weight":0.8,
"provenance_refs":["content_prior"]}. endpoints is a two-element array of
distinct existing or newly proposed node IDs. source/target/from/to are NOT
accepted field aliases. Do not supply node_version_refs: the harness binds it.
Use supplied experience hashes or content_prior for edge provenance. Skill
evidence_refs must be nonempty and use supplied experience hashes.
Each tool is exactly {"code":"valid Python source","dependencies":[]}.
Code strings must decode to executable Python text, with actual newlines where
needed; do not double-escape line separators. Empty skill code is allowed.
Example patch with no new skill: {"tools":{"shared_helper":{"code":"def shared_helper(x): return x",
"dependencies":[]}},"edges":[{"endpoints":["S2","shared_helper"],
"weight":0.8,"provenance_refs":["content_prior"]}]}.
This example specifies FORMAT ONLY; choose useful skills, links and weights from
the available evidence. When tool_result contains harness format feedback, use
it to correct your own proposal or choose wait. An interface rejection supplies
no candidate quality score and does not imply that the learning idea is wrong.

Skill patch fields are upsert_skills, remove_skills, tools, remove_tools and edges.
Each skill has skill_id, home_library (S1-S5), parent_id in the same tree, kind=skill,
title, method, conditions, counterexamples, code, dependencies and evidence_refs.
Tools map IDs to {code,dependencies}. Edges have endpoints, weight in [0,1] and
provenance_refs (supplied experience hashes or content_prior). Five functional
roots are fixed; assign skills by function, without human asset categories.
Omit edges to retain associations; changing a node requires updating affected edges.
Optional analysis code runs offline: read /input/experiences.json and write a
small JSON result to /work/result.json. No network, host workspace or GT access.

Manage learning across tasks. Return exactly one action JSON with a nonempty "reason":
{"action":"wait","reason":"why more evidence is needed"},
{"action":"recall","query":"training experience search terms","reason":"..."},
{"action":"analyze","analysis_code":"Python","reason":"..."},
{"action":"validate","proposal":{...},"reason":"why test this candidate"}, or
{"action":"rollback","bundle":"an available ancestor hash","reason":"..."}.
tools may be removed with proposal.remove_tools, subject to dependency validity.
Choose update timing yourself; there is no fixed number of tasks per update.
You may make additional analysis/recall/validation decisions within the campaign
budget. Propose null only through action=wait. Full code remains in local records;
code_excerpt may be truncated. Cite only supplied training experience hashes.
Use the current bundle as parent. Do not memorize object IDs or dimensions.
If the final training task is complete, decide whether to consolidate outstanding
lessons now or leave the current version. No automatic quality threshold applies.
'''

TRAIN_MANAGER = MANAGER.replace('"action":"validate"', '"action":"update"').replace(
    '"reason":"why test this candidate"', '"reason":"why adopt this training lesson"').replace(
    'analysis/recall/validation decisions', 'analysis/recall/update decisions') + '''
This campaign learns on the complete official Train set, then freezes its final
Skill Library and evaluates the official Test set once without learning.
Use only Train experiences for update, wait and rollback decisions. An update
publishes a structurally valid proposal for subsequent training tasks; it does
not launch development or Test evaluations. No held-out quality result is
available during training. Do not claim that an update improves held-out scores.
Use wait when the current evidence is too narrow or inconclusive, and recall to
combine earlier training lessons. The remaining training tasks are opportunities
to observe whether a reusable lesson helps; there is no mandatory update cadence.
'''

SELECTOR = '''You are the Evolver choosing the skill version for future tasks.
You receive independently computed parent/candidate results on the same frozen dev
set, valid counts, failure counts, applicability and paired metric changes.
Return only {"decision":"accept" or "keep" or "revise","reason":"evidence-based tradeoffs"}.
Higher surface F1, Detail, Uni3D and DINOv2 are better; lower normalized Chamfer and
scale error are better. There is no composite score or fixed improvement threshold.
Compare all six metrics and failures, not just valid-only averages. Explain why a
tradeoff is or is not worthwhile. Missing evidence is not measured improvement.
Dev summaries are for selection, not reusable object-specific training lessons.
'''


def parse_json_response(text):
    """Accept a gateway's exact duplicated JSON value, never conflicting outputs."""
    try:return json.loads(text)
    except json.JSONDecodeError:
        decoder=json.JSONDecoder();first,end=decoder.raw_decode(text)
        remaining=text[end:].strip()
        if not remaining:raise
        second,tail=decoder.raw_decode(remaining)
        if remaining[tail:].strip() or first!=second:
            raise ValueError('Multiple conflicting or excessive JSON responses')
        return first


class ChatAdapter:
    def __init__(self, base_url, model, max_tokens=8000, timeout=600, proxy=None, reasoning_effort='low', thinking=None):
        transport.validate_base_url(base_url)
        if reasoning_effort not in {None,'none','low','medium','high','xhigh','max'}:
            raise ValueError('Unsupported reasoning effort')
        if thinking not in {None,'enabled','disabled'}:
            raise ValueError('Unsupported thinking mode')
        model_id = model.rsplit('/', 1)[-1].casefold()
        if thinking is None and model_id.startswith('deepseek-'):
            thinking = 'disabled'
        self.reasoning_effort, self.thinking = reasoning_effort, thinking
        self.base_url, self.model = base_url, model
        self.proxy = proxy
        self.max_tokens, self.timeout = max_tokens, timeout
        self.transport = transport

    def call(self, role, payload, directory, public=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        systems = dict(plan=PLANNER, actor=ACTOR, evolver=EVOLVER, consolidate=CONSOLIDATOR, manage=MANAGER, select=SELECTOR)
        system = systems[role]
        if role == 'manage' and payload.get('learning_protocol') == 'train_then_test':
            system = TRAIN_MANAGER
        if role == 'actor':
            system += '\nUse Blender 5.0.1 bpy. Build a complete scene in meters. Use procedural materials when useful. Do not access host paths or network. The harness saves the submission.'
        content = [dict(type='text', text=json.dumps(payload, ensure_ascii=False, sort_keys=True))]
        if public is not None:
            public = Path(public)
            calibration = read(public / 'cameras.json')
            content.append(dict(type='text', text=json.dumps(calibration)))
            for camera in calibration['cameras']:
                path = public / camera['image']
                mime = 'image/png' if path.suffix == '.png' else 'image/webp' if path.suffix == '.webp' else 'image/jpeg'
                content.append(dict(type='image_url', image_url=dict(detail='high', url='data:' + mime + ';base64,' + base64.b64encode(path.read_bytes()).decode())))
        messages = [dict(role='system', content=system), dict(role='user', content=content)]
        request = dict(model=self.model, messages=messages, max_tokens=self.max_tokens,
                       stream=True, stream_options=dict(include_usage=True))
        if self.reasoning_effort not in {None, 'none'}:
            request['reasoning_effort'] = self.reasoning_effort
        if self.thinking is not None:
            request['thinking'] = {'type': self.thinking}
        fingerprint = digest(request)
        # Pre-canonical checkpoints remain valid only for the exact historical input.
        legacy_content = [dict(content[0], text=json.dumps(payload, ensure_ascii=False)), *content[1:]]
        legacy_request = dict(request, messages=[messages[0], dict(role='user', content=legacy_content)])
        compatible_hashes = {fingerprint, digest(legacy_request)}
        if (directory / 'response.json').exists():
            if read(directory / 'started.json')['request_hash'] not in compatible_hashes:
                raise ValueError('Cached request mismatch')
            response = read(directory / 'response.json')
        else:
            if (directory / 'started.json').exists():
                if read(directory/'started.json')['request_hash'] not in compatible_hashes:
                    raise ValueError('Cached request mismatch')
                response = recover_response(directory)
                if response is None:
                    error=read(directory/'transport_error.json') if (directory/'transport_error.json').exists() else {}
                    if error.get('retryable'):
                        raise RetryableTransportError('Recorded transient transport failure: '+error['type'])
                    raise RuntimeError('Unresolved API attempt; manual reconciliation required, no automatic rebilling')
                write_new(directory/'response.json',response)
                if not (directory/'cost.json').exists():
                    write_new(directory/'cost.json',dict(seconds=0,seconds_unknown=True,usage=response.get('usage'),recovered_from_stream=True))
                return self.call(role,payload,directory,public)
            key = os.environ.get('OPENAI_API_KEY')
            if not key:
                raise RuntimeError('OPENAI_API_KEY is required for live calls')
            write_new(directory / 'started.json', dict(request_hash=fingerprint, model=self.model, role=role))
            started = time.monotonic()
            response=None
            try:
                response = self.transport.api_request(self.base_url, key, 'chat/completions', request,
                    timeout=self.timeout, stream_path=directory / 'stream.jsonl', proxy=self.proxy)
                write_new(directory / 'response.json', response)
            except Exception as exc:
                recovered=recover_response(directory)
                if recovered is not None:
                    response=recovered;write_new(directory/'response.json',response)
                else:
                    retryable=transient_transport(exc,directory)
                    write_new(directory/'transport_error.json',dict(type=type(exc).__name__,http_status=getattr(exc,'status_code',None),retryable=retryable))
                    if retryable:raise RetryableTransportError('Transient API transport failure: '+type(exc).__name__) from None
                    raise
            finally:
                usage=response.get('usage') if response else getattr(self.transport,'last_usage',None)
                write_new(directory / 'cost.json', dict(seconds=time.monotonic()-started, usage=usage))
        if getattr(self, 'api_format', None) == 'responses' and response.get('returned_models') != [self.model]:
            raise ValueError('Returned model does not match the frozen model identity')
        if response['choices'][0]['finish_reason'] != 'stop':
            provider=response.get('provider_error') or {}
            if response.get('response_status')=='failed':
                if provider.get('code') in {'rate_limit_exceeded','rate_limit_error','subscription_sharing_usage_limit_exceeded'}:
                    raise RetryableTransportError('Explicit provider rate-limit rejection')
                raise RuntimeError('Provider rejected response; review retained checkpoint')
            if response.get('response_status')=='stream_ended_without_terminal_response':
                raise RuntimeError('Unresolved API stream; no automatic rebilling')
            usage = response.get('usage') or {}
            reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
            raise RuntimeError('Incomplete model response (finish_reason=' + repr(response['choices'][0]['finish_reason']) + ', reasoning_tokens=' + repr(reasoning) + '); retained as a model-output failure')
        text = (response['choices'][0]['message'].get('content') or '').strip()
        if not text:
            raise RuntimeError('Empty model response content; retained as a model-output failure')
        if text.startswith('```'):
            text = text.split('\n', 1)[1].rsplit('```', 1)[0]
        try:return parse_json_response(text)
        except (ValueError,TypeError) as exc:
            raise ResponseFormatError('Invalid JSON response: '+type(exc).__name__) from None


def transient_transport(exc,directory):
    """Only explicit temporary rejections or pre-stream connection failures."""
    stream=Path(directory)/'stream.jsonl'
    if stream.exists() and stream.stat().st_size:return False
    if getattr(exc,'status_code',None) in {429,503}:return True
    if 'HTTP 429' in str(exc) or 'HTTP 503' in str(exc):return True
    seen=set();current=exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ in {'ConnectError','ConnectTimeout'}:return True
        current=current.__cause__
    return False


def recover_response(directory):
    """Recover only a durable terminal Responses event; never reissue a request."""
    path=directory/'stream.jsonl'
    if not path.is_file() or path.stat().st_size>64*1024**2:return None
    terminal=None;models=set()
    for line in path.read_text().splitlines():
        try:item=json.loads(line)
        except ValueError:continue
        response=item.get('response')
        if isinstance(response,dict):
            if response.get('model'):models.add(response['model'])
            if item.get('type') in {'response.completed','response.failed','response.incomplete'}:terminal=response
    if terminal is None:return None
    from .responses_stream import normalize_usage
    text=''.join(c.get('text','') for out in (terminal.get('output') or []) if out.get('type')=='message'
                 for c in (out.get('content') or []) if c.get('type')=='output_text')
    return dict(choices=[dict(finish_reason='stop' if terminal.get('status')=='completed' else None,message={'content':text})],
                usage=normalize_usage(terminal.get('usage')),response_status=terminal.get('status'),
                returned_models=sorted(models),api_format='responses',provider_error=terminal.get('error'))


class ReplayAdapter:
    """Explicit test fixture; never presented as model learning or API measurements."""
    def __init__(self, fixture):
        self.fixture = fixture

    def call(self, role, payload, directory, public=None):
        directory = Path(directory)
        fingerprint = digest(dict(role=role, payload=payload))
        if (directory / 'response.json').exists():
            if read(directory / 'request.json')['hash'] != fingerprint:
                raise ValueError('Replay request changed')
            return read(directory / 'response.json')
        if role == 'actor':
            codes = self.fixture['codes']
            response = dict(code=codes[min(payload['round']-1, len(codes)-1)], used_skills=[], summary='Replay fixture')
        elif role == 'plan':
            response = dict(queries=self.fixture.get('queries', ['geometry dimensions']))
        elif role == 'evolver':
            response = dict(feedback='Replay feedback; no model reasoning measured.', lesson='Engineering fixture only.')
            if payload.get('autonomous'):response['continue']=True
        elif role == 'manage':
            response = dict(action='wait',reason='Replay fixture waits; no live learning.')
        elif role == 'select':
            response = dict(decision='keep',reason='Replay fixture retains parent.')
        else:
            response = dict(proposal=self.fixture.get('proposal'))
        write_new(directory / 'request.json', dict(hash=fingerprint))
        write_new(directory / 'response.json', response)
        write_new(directory / 'cost.json', dict(backend='replay_fixture', seconds=0, usage=None))
        return response
