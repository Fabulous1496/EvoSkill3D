"""Split extraction follows benchmark membership across archive storage parts."""
import io
import json
import tarfile

import pytest

from evoskill3d.unpack_data import unpack


@pytest.mark.parametrize('split,expected',[
    ('train',{'learn'}),('test',{'heldout','test'}),('all',{'learn','heldout','test'}),
])
def test_extract_logical_split_across_storage_archives(tmp_path,split,expected):
    root=tmp_path/'download';output=tmp_path/'extracted'
    (root/'archives').mkdir(parents=True)
    rows={}
    for storage,ids in [('train',['learn','heldout']),('test',['test'])]:
        with tarfile.open(root/'archives'/f's1-{storage}.tar.gz','w:gz') as archive:
            for task_id in ids:
                task_path=f'data/s1/{storage}/{task_id}'
                rows[task_id]=dict(id=task_id,category='s1',task_path=task_path,
                    original_split=storage,split='train' if task_id=='learn' else 'test')
                raw=task_id.encode();member=tarfile.TarInfo(task_path+'/public/instruction.txt')
                member.size=len(raw);archive.addfile(member,io.BytesIO(raw))
    index=root/'metadata/s1';index.mkdir(parents=True)
    for part in ['train','test']:
        (index/(part+'.jsonl')).write_text(''.join(json.dumps(r)+'\n'
            for r in rows.values() if r['split']==part))
    for name in ['README.md','ATTRIBUTION.csv','LICENSE.md']:
        (root/name).write_text('fixture\n')
    (root/'splits').mkdir();(root/'splits/fixture.jsonl').write_text('{}\n')
    assert unpack(root,output,categories=['s1'],split=split)==len(expected)
    assert {p.read_text() for p in (output/'data').rglob('instruction.txt')}==expected
    assert (output/'splits/fixture.jsonl').read_bytes()==(root/'splits/fixture.jsonl').read_bytes()
    assert unpack(root,output,categories=['s1'],split=split)==len(expected)
