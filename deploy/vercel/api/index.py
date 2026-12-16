import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "arena"))

import server  # noqa: E402

server._bundled()
app = server.app
