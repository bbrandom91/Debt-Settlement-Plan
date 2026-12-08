import sys
from pathlib import Path

# src modules use flat imports (`from schemas import ...`), and the dashboard
# helpers live outside src, so put both directories on the path for tests.
ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src" / "schedule_optimizer", ROOT / "dashboard"):
    sys.path.insert(0, str(path))
