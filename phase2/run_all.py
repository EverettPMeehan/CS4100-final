import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in ["feature_selection.py", "stacking.py", "online_learning.py"]:
    print(f"\n===== {script} =====", flush=True)
    subprocess.run([sys.executable, script], cwd=HERE, check=True)

