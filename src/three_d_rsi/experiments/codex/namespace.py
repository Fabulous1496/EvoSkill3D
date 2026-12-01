import ast
from pathlib import Path
import sys


def main(root, spec_path):
    import json
    spec = json.loads(Path(spec_path).read_text())
    source = Path(spec['framework_src']) / 'three_d_rsi/rsi/batch_deployment/namespace.py'
    text = source.read_text()
    changes = {
        "    bind(root,spec['package'],'/agent/dsh')\n": '',
        "                 DSH_HOME='/work/.dsh',DEEPSEEK_API_KEY='benchmark-relay-placeholder',":
        "                 CODEX_HOME='/work/.codex-home',OPENAI_API_KEY='benchmark-relay-placeholder',",
        "        for folder in ('/tmp/home','/work/.dsh'):Path(folder).mkdir()":
        "        for folder in ('/tmp/home','/work/.codex-home'):Path(folder).mkdir()\n        Path('/work/.codex-home/config.toml').write_text(Path('/input/config.toml').read_text())",
    }
    for old, new in changes.items():
        if text.count(old) != 1:
            raise ValueError('Pinned namespace structure changed')
        text = text.replace(old, new)
    tree = ast.parse(text)
    tree.body = [node for node in tree.body if not isinstance(node, ast.If)]
    namespace = dict(__name__='codex_rsi_namespace')
    exec(compile(tree, str(source) + ':codex', 'exec'), namespace)
    namespace['inside'](root, spec_path)


if __name__ == '__main__':
    main(*sys.argv[1:])
