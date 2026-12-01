"""Real namespace boundary check, without model calls or third-party CLIs."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import pytest

@pytest.mark.sandbox
def test_official_namespace_has_no_host_gt_credentials_or_external_network(tmp_path):
    from three_d_rsi.rsi import agent_namespace
    from three_d_rsi.agent.runtime_config import bootstrap_env
    with tempfile.TemporaryDirectory(prefix='rsi-native-boundary-') as td:
        td=Path(td);inp=td/'input';work=td/'work';root=td/'root'
        for p in (inp,work,root):p.mkdir()
        canary=tmp_path/'private-canary';canary.write_text('must not enter agent filesystem')
        with socket.socket(socket.AF_UNIX) as relay:
            sock=td/'relay.sock';relay.bind(str(sock));relay.listen()
            code='''import os,socket,json
from pathlib import Path
assert not Path('/scratch').exists()
assert not Path('/home/csewangboz').exists()
try:
 assert not Path('/proc/1/root/scratch').exists()
except PermissionError:
 pass
assert os.environ['OPENAI_API_KEY']=='benchmark-relay-placeholder'
assert os.environ['ANTHROPIC_API_KEY']=='benchmark-relay-placeholder'
assert 'HARNESS_TEST_SECRET' not in os.environ
try:
 Path('/proc/1/environ').read_bytes()
except PermissionError:
 pass
else:
 raise AssertionError('Supervisor must be non-dumpable')
s=socket.socket();s.settimeout(1)
try:
 s.connect(('8.8.8.8',53))
except OSError:
 pass
else:
 raise AssertionError('External network must be unavailable')
print(json.dumps({'isolated':True}))
'''
            spec=dict(engine='claude',binary=str(Path(sys.executable).resolve()),companion=None,helpers={},input=str(inp),work=str(work),relay=str(sock),
                argv=['/agent/cli','-c',code],memory_gib=8,max_tokens=100,receipt_path=str(td/'trusted-receipt.json'))
            path=td/'spec.json';path.write_text(json.dumps(spec))
            cmd=['/usr/bin/unshare','--user','--map-root-user','--mount','--pid','--fork','--kill-child=SIGKILL','--net','--ipc','--uts',
                 sys.executable,agent_namespace.__file__,str(root),str(path)]
            result=subprocess.run(cmd,env={**bootstrap_env(),'HARNESS_TEST_SECRET':'not-inherited'},text=True,capture_output=True,timeout=30)
            assert result.returncode==0,result.stderr
            assert json.loads(result.stdout)['isolated'] is True
            assert json.loads((td/'trusted-receipt.json').read_text())['peak_rss_bytes']>0
