"""Streamlit Community Cloud entry point with a path containing no spaces."""

import runpy
import sys
from pathlib import Path


project = Path(__file__).resolve().parent / "딥러닝 기초" / "기말_B"
sys.path.insert(0, str(project))
try:
    runpy.run_path(str(project / "app.py"), run_name="__main__")
finally:
    sys.path.pop(0)
