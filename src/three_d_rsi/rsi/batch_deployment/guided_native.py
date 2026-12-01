import json
from pathlib import Path
from three_d_rsi.rsi.agent_contract import parse_object
def parse_final(path):
    finals = []
    for line in Path(path).read_text().splitlines():
        try: item = json.loads(line)
        except ValueError: continue
        if item.get('type') == 'final': finals.append(item)
    if len(finals) != 1 or (finals[0].get('reason') or {}).get('kind') != 'completed':
        raise ValueError('DeepSeek Harness has no complete successful terminal turn')
    return parse_object(finals[0]['text'])
