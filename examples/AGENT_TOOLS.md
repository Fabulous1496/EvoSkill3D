# Preinstalled Actor/Evolver tools

The official Harness namespace provides read-only `/python-tools` on Python's
module path, `python3`, `rg`, and official Blender Python documentation under
`/reference/blender-python/`. Do not install packages during an experiment.

Use Pillow/OpenCV for image reading and resizing, NumPy/SciPy for arrays and
numerical analysis, scikit-image for image measurements, trimesh/Shapely for
generic geometry, and matplotlib for small explanatory plots. For example:

```python
from PIL import Image
import numpy as np
im = np.asarray(Image.open('/input/evidence/reference.jpg').convert('RGB'))
print(im.shape)
```

Read only relevant small files and previews; avoid repeatedly loading all raw
images, code and history. Actual Blender execution and the independent evaluator
are outside this namespace. No private GT, credentials or external internet is
available. Actor mode receives original public RGB inline and returns code only.
