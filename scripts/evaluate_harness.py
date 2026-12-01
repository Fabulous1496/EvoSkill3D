"""Official native Harness baseline without skill memory or learning."""
import sys
from three_d_rsi.experiments.cli import main
if __name__ == '__main__':
    sys.argv.insert(1,'harness')
    main()
