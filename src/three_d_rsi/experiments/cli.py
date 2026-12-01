"""Run direct models, official Harness baselines, RSI training or frozen RSI tests."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='workflow',required=True)
    for mode in ('direct','harness','train','test'):
        p = sub.add_parser(mode)
        p.add_argument('action',choices=('prepare','run'))
        p.add_argument('--config',type=Path,required=True,help='Local deployment JSON; credentials come only from environment variables')
        if mode in ('direct','harness'):
            p.add_argument('--limit',type=int,help='Explicit pilot subset; included in the frozen run identity')
    p = sub.add_parser('summarize')
    p.add_argument('--state',type=Path,required=True)
    args = parser.parse_args()
    if args.workflow == 'summarize':
        from .reporting import summarize
        print(json.dumps(summarize(args.state),ensure_ascii=False,indent=2));return
    from .settings import load,activate
    cfg = load(args.config)
    if hasattr(args,'limit') and args.limit is not None and args.limit<1:
        parser.error('--limit must be positive')
    # Native RSI protocols fix high effort and model-specific session budgets.
    if args.workflow in ('train','test') and cfg['reasoning_effort'] != 'high':
        parser.error('The released RSI protocol uses high reasoning effort')
    activate(cfg)
    if args.workflow in ('direct','harness'):
        from . import baseline
        getattr(baseline,args.action)(cfg,args.workflow,args.limit)
    else:
        from . import rsi
        getattr(rsi,args.action)(cfg,args.workflow)


if __name__ == '__main__':
    main()
