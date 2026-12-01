"""One concise root LOG; runs within the batch allocation."""
import boot
import datetime
import os
import time
from three_d_rsi.rsi.store import read


def refresh():
    path=boot.STATE/'progress.json'
    progress=read(path) if path.exists() else {}
    lines=['DeepSeek V4.1 Flash 1017 / high / official dsh / batch RSI v2',
        '更新: '+datetime.datetime.now().astimezone().isoformat(),
        'Job: '+os.environ.get('SLURM_JOB_ID','见提交回执'),
        '状态: '+progress.get('status','pending'),
        f"训练: {progress.get('train_tasks_complete',0)}/100题，完成 {progress.get('train_attempts_complete',0)} 次评分尝试；历史完成 {progress.get('batches_complete',0)}/20 批",
        f"测试: {progress.get('test_complete',0)}/900；训练冻结后开始，Test只读不学习",
        '流程: 5题初做 -> Evolver分析 -> 选0–2题重试；每题最多3次；5做题/4评分',
        '本轮从TR001/空learned Library开始；旧RSI暂停，结果不混入。']
    for complete in sorted((boot.STATE/'batches').glob('*/complete.json')):
        info=read(complete)
        lines.append(f"批{complete.parent.name}: TR{info['first']+1:03d}–TR{info['end']:03d}完成")
    runs=sorted((boot.STATE/'train/runs').glob('*/allocation.json'))
    active=[p.parent.name for p in runs if not (p.parent/'summary.json').exists()]
    if active: lines.append('当前训练活动: '+', '.join(active))
    reviews=[p.parent for p in (boot.STATE/'batches').glob('*/review-*/start.json')
        if not (p.parent/'complete.json').exists() and not (p.parent/'skipped.json').exists()]
    if reviews: lines.append('当前维护阶段: '+', '.join(p.parent.name+'/'+p.name for p in reviews))
    log=boot.LOG
    log.parent.mkdir(parents=True,exist_ok=True)
    temporary=log.with_suffix('.log.tmp');temporary.write_text('\n'.join(lines)+'\n');temporary.replace(log)


if __name__=='__main__':
    while True:
        try: refresh()
        except Exception as exc: print(type(exc).__name__,flush=True)
        time.sleep(60)
