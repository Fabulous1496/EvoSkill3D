"""Trusted supervisor accounting; never accept worker-authored resource receipts."""
import json
import math
import os
from pathlib import Path
import signal

RECEIPT = 'supervisor_resources.json'

def budgets(wall, cpu=None):
    cpu = wall if cpu is None else cpu
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in (wall, cpu)):
        raise ValueError('CPU and wall budgets must be finite positive seconds')
    return float(wall), float(cpu)

def write_receipt(output, value):
    output.mkdir(parents=True, exist_ok=True)
    temp = output / (RECEIPT + '.tmp')
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(output / RECEIPT)

def read_receipt(output, *, outer_timeout=False):
    path = Path(output) / RECEIPT
    value = json.loads(path.read_text()) if path.is_file() else dict(schema='sandbox-resources-1', available=False)
    if outer_timeout:
        # Preserve an already observed CPU/memory/etc cause if cleanup ran out of wall time.
        if not value.get('termination_reason') or value['termination_reason'] == 'completed':
            value['termination_reason'] = 'wall_limit'
        value['outer_wall_limit_reached'] = True
    return value

class Usage:
    def __init__(self):
        self.cpu_by_process = {}
        self.peak_rss = self.peak_threads = self.peak_processes = 0
        self.cpu = 0.0

    def sample(self, proc):
        rss = threads = count = 0
        for p in proc.iterdir():
            if not p.name.isdigit() or p.name == '1':
                continue
            try:
                fields = (p/'stat').read_text().rsplit(')', 1)[1].split()
                # PID + starttime survives PID reuse. Retain exited processes' observed CPU.
                key = (p.name, fields[19])
                ticks = int(fields[11]) + int(fields[12])
                self.cpu_by_process[key] = max(ticks, self.cpu_by_process.get(key, 0))
                for line in (p/'status').read_text().splitlines():
                    if line.startswith('VmRSS:'):rss += int(line.split()[1])*1024
                    if line.startswith('Threads:'):threads += int(line.split()[1])
                count += 1
            except (FileNotFoundError, ProcessLookupError):
                continue
        self.cpu = max(self.cpu, sum(self.cpu_by_process.values()) / os.sysconf('SC_CLK_TCK'))
        self.peak_rss = max(self.peak_rss, rss)
        self.peak_threads = max(self.peak_threads, threads)
        self.peak_processes = max(self.peak_processes, count)
        return dict(cpu_seconds=self.cpu, rss_bytes=rss, threads=threads, processes=count)

    def reap(self, usage):
        # wait4 includes the child and children it waited for; do not add it twice.
        self.cpu = max(self.cpu, usage.ru_utime + usage.ru_stime)
        self.peak_rss = max(self.peak_rss, int(usage.ru_maxrss)*1024)

    def record(self):
        return dict(cpu_seconds=self.cpu, peak_rss_bytes=self.peak_rss,
                    peak_processes=self.peak_processes, peak_threads=self.peak_threads,
                    sampling_interval_seconds=0.05,
                    accounting='sampled aggregate high-water plus wait4; short-lived descendants may be missed; RSS may count shared pages more than once')

def exceeded(sample, wall, *, cpu_limit, wall_limit, memory_bytes):
    if sample['cpu_seconds'] >= cpu_limit:return 'cpu_limit'
    if sample['rss_bytes'] > memory_bytes:return 'memory_limit'
    if sample['processes'] > 64:return 'process_limit'
    if sample['threads'] > 512:return 'thread_limit'
    if wall >= wall_limit:return 'wall_limit'
    return None

def exit_reason(code, *, encoded=False):
    if code == 0:return 'completed'
    sig = -code if code < 0 else code - 128 if encoded and code >= 128 else None
    if sig == signal.SIGXCPU:return 'cpu_limit'
    if sig == signal.SIGXFSZ:return 'file_size_limit'
    if sig in (signal.SIGSEGV, signal.SIGABRT, signal.SIGBUS, signal.SIGILL, signal.SIGFPE):return 'native_crash'
    if sig == signal.SIGKILL:return 'unknown_sigkill'
    return 'worker_error'
