"""Controller-owned immutable records. Never execute candidate code on the host."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(',', ':')).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    write_bytes_new(path, encoded(value) + b'\n')


def write_bytes_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.pending-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Atomic publication without overwriting an existing record.
        sync_directory(path.parent)
    finally:
        os.unlink(temporary)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.pending-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(encoded(value) + b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,100}', value):
        raise ValueError('Invalid record identifier')
    return value


class SkillLibrary:
    """Bottom-layer immutable shared skills and append-only training experiences."""
    def __init__(self, root):
        self.root = Path(root)

    def index_skills(self, bundle):
        """Store skill bodies once; bundle IDs pin tree/graph organization separately."""
        entries={}
        for kind,nodes in [('shared',bundle['tools']),('tree_skill',bundle['skills'])]:
            for key,node in nodes.items():
                if node.get('kind')=='category':continue
                record=dict(skill_id=key,kind=kind,definition=node)
                ref=digest(record);path=self.root/'skills'/(ref+'.json')
                if path.exists():
                    if read(path)!=record:raise ValueError('Library skill modified')
                else:write_new(path,record)
                entries[key]=ref
        shared=dict(schema_version='shared-skill-bundle-1',skills={key:entries[key] for key in bundle['tools']})
        shared_ref=digest(shared);shared_path=self.root/'shared_bundles'/(shared_ref+'.json')
        if not shared_path.exists():write_new(shared_path,shared)
        elif read(shared_path)!=shared:raise ValueError('Shared skill bundle modified')
        index=dict(bundle=digest(bundle),shared_bundle=shared_ref,skills=entries)
        path=self.root/'skill_indexes'/(digest(bundle)+'.json')
        if not path.exists():write_new(path,index)
        elif read(path)!=index:raise ValueError('Library index modified')
        return entries

    def get_skill(self, reference):
        value=read(self.root/'skills'/(identifier(reference)+'.json'))
        if digest(value)!=reference:raise ValueError('Library skill modified')
        return value

    def append(self, experience):
        if experience.get('split') != 'train':
            raise ValueError('Only training experiences enter the library')
        key = digest(experience)
        path = self.root / 'experiences' / (key + '.json')
        if path.exists():
            if read(path) != experience:
                raise ValueError('Experience hash mismatch')
        else:
            write_new(path, experience)
        return key

    def get(self, key):
        value = read(self.root / 'experiences' / (identifier(key) + '.json'))
        if digest(value) != key:
            raise ValueError('Experience modified')
        return value


    def append_trajectory(self, record):
        if record.get('split')!='train':raise ValueError('Only training trajectories enter Skill Library')
        refs=record.get('experience_refs',[])
        if not refs or len(set(refs))!=len(refs):raise ValueError('Ordered unique experiences required')
        rounds=[self.get(ref)['round'] for ref in refs]
        if rounds!=sorted(rounds):raise ValueError('Trajectory must preserve round order')
        key=digest(record);path=self.root/'trajectories'/(key+'.json')
        if path.exists():
            if read(path)!=record:raise ValueError('Trajectory modified')
        else:write_new(path,record)
        return key

    def trajectory(self, key):
        record=read(self.root/'trajectories'/(identifier(key)+'.json'))
        if digest(record)!=key:raise ValueError('Trajectory modified')
        return dict(**record,experiences=[self.get(ref) for ref in record['experience_refs']])


# Existing integrations keep their import while the public name is Skill Library.
Library=SkillLibrary
