"""Portable deployment paths; never searches a workstation for credentials."""
from pathlib import Path
import json,os,sys
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[2]
sys.path.insert(0,str(HERE))
CONFIG_PATH=Path(os.environ['BATCH_RSI_RUNTIME']).resolve() if os.environ.get('BATCH_RSI_RUNTIME') else None
RUNTIME=json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH else {}
ROOT=HERE.parents[3]
BASE=IMAGE=GUIDED=HERE
RELEASE=ROOT
STATE=Path(RUNTIME.get('state','./batch-rsi-state')).resolve()
REPORT=STATE/'deployment-reports'
LOG=Path(RUNTIME.get('log',str(STATE/'LOG.txt'))).resolve()
MODEL=RUNTIME.get('model','deepseek-v4.1-flash-1017')
POLICY = dict(protocol='deepseek-batch-rsi100-v2', batch_size=5, task_workers=5,
    scoring_workers=4, attempts_per_train_task=3, retry_tasks_per_batch=2,
    review_waves_per_batch=3, actor_max_tokens=128000,
    evolver_max_tokens=32768, evolver_session_seconds=1200, evolver_requests=24,
    evolver_context_window=196608, compaction_threshold=.55,
    library_utf8_bytes=196608, selected_context_utf8_bytes=131072,
    catalog_page_utf8_bytes=24000, summary_chars=2400,
    recent_batch_summaries=3, native_request_bytes=2500000,
    test_learning=False, empty_learned_library=True, start='TR001')
for key in ('task_workers', 'scoring_workers', 'test_task_workers', 'retry_tasks_per_batch'):
    if key in RUNTIME:
        POLICY[key] = RUNTIME[key]
POLICY.setdefault('test_task_workers', 12)
