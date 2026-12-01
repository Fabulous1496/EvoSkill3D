"""Offline Evolver analysis bootstrap. Only sanitized training records are mounted."""
import os
import sys

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
sys.path.insert(0, '/runtime')
exec(compile(open('/code.py').read(), '/code.py', 'exec'),
     {'__name__': '__main__', '__file__': '/code.py'})
