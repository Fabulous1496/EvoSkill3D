"""Allowlisted model inputs and numerical feedback. Human labels stay controller-side."""
import hashlib
import json
import math
from pathlib import Path
import shutil

from .store import write_new

OUTPUT_CONTRACT = ('Use Blender 5.0 Python (bpy). Supply complete, syntactically valid Python code in the required response format. '
    'Build a standalone scene at frame 1, in meters (unit scale_length=1). '
    'Leave visible, finite, nonempty mesh geometry; convert procedural geometry to mesh or realize its instances. '
    'Use built-in/procedural materials with no external assets or add-ons. '
    'Keep distinct physical objects separately positioned; do not add a background plane absent from the reference. '
    'Do not render, modify render settings or compositing, create cameras/lights, access the network, or read host files. '
    'The harness saves prediction.blend and controls all cameras, lighting and rendering. '
    'The default execution budget is 1800 cumulative CPU seconds and 1800 wall seconds with 32 GiB memory; evaluated geometry must stay below 20 million triangles. The single-file limit, including prediction.blend, is 128 MiB; /work has 256 MiB and 1024 inodes, /tmp has 512 MiB and 4096 inodes. Limits are 256 open files, 64 processes and 512 threads. The model-visible harness_limits field lists actual role, analysis, preview, library and retry budgets; do not treat a summarized context view as deletion of stored evidence.')

INSTRUCTION = ('Reconstruct the complete object or scene in all supplied RGB views using Blender Python. '
               'Use the calibrated cameras, meters, and the supplied world frame. Preserve dimensions, '
               'orientation, detail, materials and relative placement. One global XYZ translation is '
               'ignored by scoring; rotation, scale and per-object alignment are not fitted. '
               'Do not infer an asset class label. Organize reusable skills by their function. ' + OUTPUT_CONTRACT)
def instruction_for(config):
    # Freeze this string per episode so a reviewed deployment migration can retain
    # the exact inputs of an already-started episode while new episodes see new budgets.
    return INSTRUCTION.replace(
        '1800 cumulative CPU seconds and 1800 wall seconds with 32 GiB memory',
        f"{config['actor_timeout_seconds']} cumulative CPU seconds and {config['actor_timeout_seconds']} wall seconds with {config['sandbox_memory_gb']} GiB memory")

CAMERA_KEYS = {'camera_id', 'image', 'resolution', 'pixel_aspect', 'projection',
               'T_world_from_camera', 'near_m', 'far_m', 'ortho_scale_m', 'camera_to_pixel',
               'K', 'lens_mm', 'sensor_width_mm', 'sensor_height_mm', 'sensor_fit',
               'shift_x', 'shift_y'}


def snapshot_public(source, destination):
    source, destination = Path(source).resolve(), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    raw = json.loads((source / 'cameras.json').read_text())
    cameras = []
    if not 0 < len(raw['cameras']) <= 64:
        raise ValueError('Invalid number of cameras')
    for index, original in enumerate(raw['cameras']):
        image = (source / original['image']).resolve()
        if not image.is_relative_to(source) or not image.is_file() or image.stat().st_size > 32 * 1024**2:
            raise ValueError('Public image escapes input or exceeds budget')
        if image.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.webp'}:
            raise ValueError('Unsupported public image')
        expected = original.get('sha256')
        actual = hashlib.sha256(image.read_bytes()).hexdigest()
        if expected and expected != actual:
            raise ValueError('Public image hash mismatch')
        name = f'view_{index:03d}{image.suffix.lower()}'
        shutil.copyfile(image, destination / name)
        camera = {k: original[k] for k in CAMERA_KEYS if k in original}
        camera.update(camera_id=f'camera_{index:03d}', image=name, sha256=actual)
        cameras.append(camera)
    # No asset ID, source path, name, family, annotations or render metadata.
    manifest = dict(schema_version='rsi-public-cameras-0.1', unit='m',
                    coordinate_frame='Blender world', cameras=cameras)
    write_new(destination / 'cameras.json', manifest)
    (destination / 'instruction.txt').write_text(INSTRUCTION)
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in destination.iterdir()}


def verify_public(path, hashes):
    for name, expected in hashes.items():
        if hashlib.sha256((Path(path) / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Frozen public input changed')


def feedback(scores):
    """Training scores and normalized regional boxes; no raw GT or asset labels."""
    from three_d_rsi.metrics import public_report,local_surface_f1,regional_feedback
    public=public_report(scores)
    result = dict(status=public['status'],feedback_schema=public['feedback_schema'],metrics=public['metrics'],
        auxiliary_metrics=dict(local_surface_f1=local_surface_f1(scores)),
        regional_feedback=regional_feedback(scores))
    if isinstance(scores.get('evaluation_diagnostics'), dict):
        result['evaluation_diagnostics'] = resource_feedback(scores['evaluation_diagnostics'])
    return result


def validate_manifest(manifest):
    if set(manifest) != {'schema_version', 'tasks'} or manifest['schema_version'] != 'rsi-tasks-0.1':
        raise ValueError('Invalid task manifest')
    ids, families = set(), {}
    from .store import identifier
    for task in manifest['tasks']:
        if not {'task_id', 'family', 'split', 'public', 'gt'} <= set(task):
            raise ValueError('Task requires ID, family, split, public and GT')
        identifier(task['task_id'])
        if task['task_id'] in ids or task['split'] not in {'train', 'dev', 'test'}:
            raise ValueError('Duplicate task or invalid split')
        if not isinstance(task['family'], str) or not task['family']:
            raise ValueError('Controller-owned family required')
        if task['family'] in families and families[task['family']] != task['split']:
            raise ValueError('Family leaks across splits')
        ids.add(task['task_id'])
        families[task['family']] = task['split']
    return manifest


RESOURCE_LABELS = {
    'stage': {'geometry', 'render', 'loading', 'validated'},
    'termination_reason': {'completed', 'cpu_limit', 'wall_limit', 'memory_limit', 'process_limit',
        'thread_limit', 'file_size_limit', 'native_crash', 'unknown_sigkill', 'worker_error',
        'unreadable_prediction', 'missing_prediction', 'validation_bootstrap_error'},
    'failure_origin': {'actor', 'validation_infrastructure', 'evaluator_resource_limit',
        'evaluator', 'prediction_or_evaluator'},
}
RESOURCE_NUMBERS = {'cpu_seconds', 'wall_seconds', 'peak_rss_bytes', 'peak_processes', 'peak_threads',
    'cpu_timeout_seconds', 'wall_timeout_seconds', 'memory_gb', 'memory_gib', 'execution_seconds'}

def resource_feedback(value):
    """Only known reasons and finite resource numbers; never paths or arbitrary messages."""
    result = {}
    for key, allowed in RESOURCE_LABELS.items():
        item = value.get(key)
        if isinstance(item, str) and item in allowed:result[key] = item
    for key in RESOURCE_NUMBERS:
        item = value.get(key)
        if type(item) in (int, float) and math.isfinite(item) and item >= 0:result[key] = item
    for key in ('resources', 'artifact_validation'):
        if isinstance(value.get(key), dict):
            result[key] = resource_feedback({k:v for k,v in value[key].items() if k not in {'resources','artifact_validation'}})
    return result

def execution_feedback(execution):
    return {**{k: execution[k] for k in ('status', 'seconds') if k in execution},
            **resource_feedback(execution)}
