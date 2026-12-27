"""
Step 1 of the Elo predictor: build a rating-balanced training subset.

Streams the monthly lichess PGN dump once and keeps games that
  - use one of the top 5 time controls,
  - finished normally or on time (no abandoned / unfinished games),
  - are long enough to say something about the players,
  - carry lichess engine evaluations ([%eval]) on their moves.

Games are spread evenly across rating bands so the model sees as many
1000-rated games as 2500-rated ones. Each (time control, rating band)
bucket is capped at GAMES_PER_BUCKET games.

Output: data/games_subset.csv.gz, one row per game with its headers and
the raw movetext (moves + evals + clocks) for the feature step.
"""

import csv
import gzip
import io
import re
import sys
import time
from collections import Counter
from pathlib import Path

import zstandard as zstd

# ============================================================
# Configuration
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
ZST_FILE = PROJECT_DIR / "lichess_db_standard_rated_2026-07.pgn.zst"
OUTPUT_DIR = PROJECT_DIR / "data"
OUTPUT_FILE = OUTPUT_DIR / "games_subset.csv.gz"

# Top 5 time controls by game count (see recon_output/timecontrol.csv).
TIME_CONTROLS = {"60+0", "180+0", "300+0", "600+0", "180+2"}

# Only games that ended on the board or on the clock.
TERMINATIONS = {"Normal", "Time forfeit"}

# Games shorter than this (in half-moves) are dropped.
MIN_PLIES = 20

# Rating bands are BAND_WIDTH wide. Ratings outside
# [LOWEST_BAND, HIGHEST_BAND] fall into the edge bands.
BAND_WIDTH = 100
LOWEST_BAND = 600
HIGHEST_BAND = 2800

# Maximum games kept per (time control, rating band).
GAMES_PER_BUCKET = 5000

PROGRESS_INTERVAL = 200_000

OUTPUT_COLUMNS = [
    "game_id", "time_control", "white_elo", "black_elo",
    "result", "termination", "eco", "opening", "plies", "movetext",
]

HEADER_PATTERN = re.compile(r'^\[([A-Za-z0-9_]+)\s+"(.*)"\]$')
MOVE_NUMBER_PATTERN = re.compile(r'\d+\.\.\.|\d+\.')

# ============================================================
# Helpers
# ============================================================


def rating_band(white_elo, black_elo):
    """Band of the game's average rating (players are usually close)."""
    average = (white_elo + black_elo) / 2
    band = int(average // BAND_WIDTH) * BAND_WIDTH
    return min(max(band, LOWEST_BAND), HIGHEST_BAND)


def count_plies(movetext):
    """Number of half-moves, ignoring the {...} comments."""
    without_comments = re.sub(r'\{[^}]*\}', '', movetext)
    return len(MOVE_NUMBER_PATTERN.findall(without_comments))


def iterate_games(filename):
    """Yield (headers, movetext, compressed_position) for each game."""
    with open(filename, "rb") as compressed:
        reader = zstd.ZstdDecompressor().stream_reader(compressed)
        text = io.TextIOWrapper(
            reader, encoding="utf-8", errors="replace"
        )

        headers = {}

        for line in text:
            if line.startswith("["):
                match = HEADER_PATTERN.match(line.strip())
                if match:
                    key, value = match.groups()
                    headers[key] = value
            elif line.strip() and headers:
                # Lichess writes the whole movetext on one line.
                yield headers, line.strip(), compressed.tell()
                headers = {}


def keep_game(headers, movetext):
    """Cheap header checks first, then the movetext checks."""
    if headers.get("TimeControl") not in TIME_CONTROLS:
        return False
    if headers.get("Termination") not in TERMINATIONS:
        return False
    if headers.get("Result") not in {"1-0", "0-1", "1/2-1/2"}:
        return False
    if "WhiteRatingDiff" not in headers:
        return False
    if "%eval" not in movetext:
        return False
    return True


# ============================================================
# Main scan
# ============================================================


def build_subset(max_games=None):
    OUTPUT_DIR.mkdir(exist_ok=True)

    file_size = ZST_FILE.stat().st_size
    bucket_counts = Counter()
    total_buckets = len(TIME_CONTROLS) * (
        (HIGHEST_BAND - LOWEST_BAND) // BAND_WIDTH + 1
    )

    scanned = 0
    kept = 0
    start_time = time.time()

    with gzip.open(OUTPUT_FILE, "wt", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(OUTPUT_COLUMNS)

        for headers, movetext, position in iterate_games(ZST_FILE):
            scanned += 1

            if scanned % PROGRESS_INTERVAL == 0:
                elapsed = time.time() - start_time
                full = sum(
                    1 for c in bucket_counts.values()
                    if c >= GAMES_PER_BUCKET
                )
                print(
                    f"\r{position / file_size * 100:6.2f}% | "
                    f"scanned {scanned:,} | kept {kept:,} | "
                    f"full buckets {full}/{total_buckets} | "
                    f"{scanned / elapsed:,.0f} games/s",
                    end="", flush=True,
                )
                if full == total_buckets:
                    break

            if max_games and scanned >= max_games:
                break

            if not keep_game(headers, movetext):
                continue

            try:
                white_elo = int(headers["WhiteElo"])
                black_elo = int(headers["BlackElo"])
            except (KeyError, ValueError):
                continue

            bucket = (
                headers["TimeControl"],
                rating_band(white_elo, black_elo),
            )
            if bucket_counts[bucket] >= GAMES_PER_BUCKET:
                continue

            plies = count_plies(movetext)
            if plies < MIN_PLIES:
                continue

            bucket_counts[bucket] += 1
            kept += 1

            writer.writerow([
                headers.get("Site", "").rsplit("/", 1)[-1],
                headers["TimeControl"],
                white_elo,
                black_elo,
                headers["Result"],
                headers["Termination"],
                headers.get("ECO", ""),
                headers.get("Opening", ""),
                plies,
                movetext,
            ])

    elapsed = time.time() - start_time
    print()
    print(f"Done in {elapsed / 60:.1f} min. "
          f"Scanned {scanned:,} games, kept {kept:,}.")

    # Small summary table: games per time control and rating band.
    summary_path = OUTPUT_DIR / "subset_bucket_counts.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_control", "rating_band", "games"])
        for (tc, band), count in sorted(bucket_counts.items()):
            writer.writerow([tc, band, count])
    print(f"Wrote {OUTPUT_FILE} and {summary_path}")


if __name__ == "__main__":
    # Optional argument: stop after this many scanned games (for testing).
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    build_subset(limit)
