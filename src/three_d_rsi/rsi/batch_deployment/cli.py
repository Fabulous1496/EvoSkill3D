"""Entry point keeps the deployment's legacy module names process-local."""
from pathlib import Path
import sys
def main():
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from launch import main as run
    run()
