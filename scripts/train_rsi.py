"""Train the Library, Tree and Graph."""
import sys
from evoskill3d.experiments.cli import main
if __name__ == '__main__':
    sys.argv.insert(1,'train')
    main()
