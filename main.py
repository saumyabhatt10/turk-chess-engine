"""
Run the whole chess project: a live board where you play a human or
Turk and get a live Elo estimate, or review a pasted game.

    .venv\\Scripts\\python.exe main.py

This file just hands off to elo/live_board.py -- it lives here, at the
project root, because it's the one command anyone actually runs to
use the app. The implementation stays in elo/, alongside the rest of
the Elo-prediction pipeline it's built on (features.py, train.py) and
the files it reuses (vs_turk.py, review.py).

(This file used to be a one-off script for peeking at the first 100
lines of the lichess database -- replaced here since dataset_head.txt
and dataset_stats.py/recon_output/ already cover that, documented in
elo/METHODOLOGY.md, and a scratch script isn't worth a second copy.)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "elo"))
import live_board

if __name__ == "__main__":
    live_board.main()
