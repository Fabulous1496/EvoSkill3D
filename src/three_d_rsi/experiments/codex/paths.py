"""Paths resolved from this installation and explicit deployment configuration."""
import hashlib
from pathlib import Path
import boot

SOURCE = Path(__file__).resolve().parents[3]
DEPLOYMENT = SOURCE / 'three_d_rsi/rsi/batch_deployment'
PARTITION = SOURCE / 'three_d_rsi/configs/batch-rsi.train100-test900.json'
MODEL = boot.MODEL
REVISION = 'codex-high-rsi-train100-test900-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
