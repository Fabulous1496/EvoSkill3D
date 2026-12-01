"""Extract selected dataset archives without replacing existing files."""
import argparse,gzip,shutil,tarfile
from pathlib import Path,PurePosixPath
from evoskill3d.data import load_tasks

CATEGORIES=('s1','s2','s3','s4','s5','hardset')


def unpack(root,output,categories=('all',),split='all'):
    root=Path(root).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    categories=CATEGORIES if 'all' in categories else categories
    if split not in {'all','train','test'} or any(c not in CATEGORIES for c in categories):
        raise ValueError('Unknown category or split')
    wanted=None
    if split=='all':
        selected=[(c,s) for c in categories for s in ('train','test') if not (c=='hardset' and s=='train')]
    else:
        wanted={}
        for category in categories:
            for row in load_tasks(root,category,split):
                path=PurePosixPath(row['task_path'])
                if (len(path.parts)!=4 or path.parts[:2]!=('data',category)
                        or path.parts[2] not in {'train','test'} or '..' in path.parts
                        or path.parts[3]!=row['id'] or row['split']!=split):
                    raise ValueError('Invalid task path or split in index')
                wanted.setdefault((category,path.parts[2]),set()).add(path.as_posix()+'/')
        selected=list(wanted)
    if not selected:raise ValueError('No archives for this selection')
    if output!=root:
        metadata=[p for name in ['metadata','splits','LICENSES'] for p in (root/name).rglob('*') if p.is_file()]
        metadata += [root/name for name in ['README.md','ATTRIBUTION.csv','LICENSE.md']]
        for source in metadata:
            target=output/source.relative_to(root)
            if not target.resolve().is_relative_to(output) or any(p.is_symlink() for p in [target,*target.parents] if p!=output and p.is_relative_to(output)):
                raise ValueError('Metadata output crosses a symlink')
            target.parent.mkdir(parents=True,exist_ok=True)
            data=source.read_bytes()
            if target.exists():
                if not target.is_file() or target.read_bytes()!=data:raise ValueError('Existing metadata differs')
            else:
                with target.open('xb') as stream:stream.write(data)
    count=0
    for category,part in selected:
        archive=root/'archives'/f'{category}-{part}.tar.gz';prefix=f'data/{category}/{part}/'
        with gzip.open(archive,'rb') as compressed:
            with tarfile.open(fileobj=compressed,mode='r|') as tar:
                seen=set();found=set()
                for member in tar:
                    path=PurePosixPath(member.name)
                    if not member.isfile() or path.is_absolute() or '..' in path.parts or not member.name.startswith(prefix) or member.name in seen:
                        raise ValueError('Invalid archive member')
                    seen.add(member.name)
                    task_prefix='/'.join(path.parts[:4])+'/'
                    if wanted is not None:
                        if task_prefix not in wanted[(category,part)]:continue
                        found.add(task_prefix)
                    target=output.joinpath(*path.parts)
                    if not target.resolve().is_relative_to(output) or any(p.is_symlink() for p in [target,*target.parents] if p!=output and p.is_relative_to(output)):
                        raise ValueError('Output path crosses a symlink')
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with tar.extractfile(member) as source:
                        if target.exists():
                            if not target.is_file() or target.stat().st_size!=member.size:raise ValueError('Existing file differs: '+member.name)
                            with target.open('rb') as old:
                                while True:
                                    chunk=source.read(1024*1024)
                                    if not chunk:break
                                    if old.read(len(chunk))!=chunk:raise ValueError('Existing file differs: '+member.name)
                        else:
                            destination=target.open('xb')
                            try:
                                with destination:shutil.copyfileobj(source,destination,1024*1024)
                            except BaseException:
                                target.unlink(missing_ok=True);raise
                    count+=1
                if wanted is not None and found!=wanted[(category,part)]:
                    raise ValueError('Archive is missing indexed tasks')
            while compressed.read(1024*1024):pass  # Consume gzip trailer/CRC too.
        print(f'Extracted {category}/{part}',flush=True)
    return count


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True,help='Downloaded HF dataset directory')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--category',nargs='+',choices=['all',*CATEGORIES],default=['all'])
    p.add_argument('--split',choices=['all','train','test'],default='all',
                   help='Benchmark split from metadata; archive storage partitions may differ')
    a=p.parse_args();print(f'Files: {unpack(a.root,a.output,a.category,a.split)}')

if __name__=='__main__':main()
