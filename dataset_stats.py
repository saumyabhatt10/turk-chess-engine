import re
import zstandard as zstd
import pandas as pd
from collections import Counter
from pathlib import Path
import time

# ============================================================
# Configuration
# ============================================================

ZST_FILE = "lichess_db_standard_rated_2026-07.pgn.zst"
OUTPUT_DIR = Path("recon_output")

# How often progress is displayed.
PROGRESS_INTERVAL = 100_000

# ============================================================
# PGN parsing
# ============================================================

HEADER_PATTERN = re.compile(r'^\[([A-Za-z0-9_]+)\s+"(.*)"\]$')


def parse_headers(lines):
    headers = {}

    for line in lines:
        line = line.strip()

        if not line:
            break

        match = HEADER_PATTERN.match(line)

        if match:
            key, value = match.groups()
            headers[key] = value

    return headers


# ============================================================
# Progress display
# ============================================================

def format_time(seconds):
    if seconds < 60:
        return f"{seconds:.0f}s"

    minutes = seconds / 60

    if minutes < 60:
        return f"{minutes:.1f}m"

    hours = minutes / 60
    return f"{hours:.1f}h"


def print_progress(
    processed_games,
    compressed_size,
    compressed_position,
    start_time
):
    elapsed = time.time() - start_time

    percent = min(
        compressed_position / compressed_size * 100,
        100
    )

    games_per_second = (
        processed_games / elapsed
        if elapsed > 0
        else 0
    )

    if percent > 0 and games_per_second > 0:
        estimated_total_games = (
            processed_games / (percent / 100)
        )

        remaining_games = max(
            estimated_total_games - processed_games,
            0
        )

        eta_seconds = (
            remaining_games / games_per_second
        )
    else:
        eta_seconds = None

    elapsed_str = format_time(elapsed)

    if eta_seconds is not None:
        eta_str = format_time(eta_seconds)
    else:
        eta_str = "calculating..."

    print(
        f"\r"
        f"Progress: {percent:6.2f}% | "
        f"Games: {processed_games:,} | "
        f"Speed: {games_per_second:,.0f} games/s | "
        f"Elapsed: {elapsed_str} | "
        f"ETA: {eta_str}",
        end="",
        flush=True
    )


# ============================================================
# Dataset scan
# ============================================================

def scan_dataset(filename):
    stats = {
        "Event": Counter(),
        "Site": Counter(),
        "Date": Counter(),
        "Round": Counter(),
        "Result": Counter(),
        "UTCDate": Counter(),
        "UTCTime": Counter(),
        "WhiteElo": Counter(),
        "BlackElo": Counter(),
        "WhiteRatingDiff": Counter(),
        "BlackRatingDiff": Counter(),
        "ECO": Counter(),
        "Opening": Counter(),
        "TimeControl": Counter(),
        "Termination": Counter(),
    }

    total_games = 0
    missing = Counter()

    file_size = Path(filename).stat().st_size
    start_time = time.time()

    print()
    print("=" * 80)
    print("SCANNING DATASET")
    print("=" * 80)
    print(f"File: {filename}")
    print(f"Compressed size: {file_size / (1024 ** 3):.2f} GB")
    print()

    dctx = zstd.ZstdDecompressor()

    with open(filename, "rb") as compressed:
        with dctx.stream_reader(compressed) as reader:

            # Read manageable chunks instead of loading the entire
            # decompressed dataset into memory.
            buffer = b""

            while True:
                chunk = reader.read(16 * 1024 * 1024)

                if not chunk:
                    break

                buffer += chunk

                # Games are separated by a blank line before [Event.
                parts = re.split(
                    rb'\n\s*\n(?=\[Event )',
                    buffer
                )

                # Keep the final incomplete game for the next chunk.
                buffer = parts.pop()

                for raw_game in parts:
                    try:
                        game = raw_game.decode(
                            "utf-8",
                            errors="replace"
                        )
                    except Exception:
                        continue

                    headers = parse_headers(
                        game.splitlines()
                    )

                    if not headers:
                        continue

                    total_games += 1

                    for field in stats:
                        value = headers.get(field)

                        if value is None or value == "":
                            missing[field] += 1
                        else:
                            stats[field][value] += 1

                    if total_games % PROGRESS_INTERVAL == 0:
                        print_progress(
                            total_games,
                            file_size,
                            compressed.tell(),
                            start_time
                        )

            # Process the final buffered game.
            if buffer.strip():
                try:
                    game = buffer.decode(
                        "utf-8",
                        errors="replace"
                    )

                    headers = parse_headers(
                        game.splitlines()
                    )

                    if headers:
                        total_games += 1

                        for field in stats:
                            value = headers.get(field)

                            if value is None or value == "":
                                missing[field] += 1
                            else:
                                stats[field][value] += 1

                except Exception:
                    pass

    elapsed = time.time() - start_time

    print_progress(
        total_games,
        file_size,
        file_size,
        start_time
    )

    print()
    print()
    print("=" * 80)
    print("SCAN COMPLETE")
    print("=" * 80)
    print(f"Total games: {total_games:,}")
    print(f"Time taken: {format_time(elapsed)}")

    if elapsed > 0:
        print(
            f"Average speed: "
            f"{total_games / elapsed:,.0f} games/s"
        )

    print("=" * 80)

    return total_games, stats, missing


# ============================================================
# DataFrame creation
# ============================================================

def counter_to_dataframe(counter, category, total_games):
    df = pd.DataFrame(
        counter.items(),
        columns=[category, "Games"]
    )

    if not df.empty:
        df["Percentage"] = (
            df["Games"] / total_games * 100
        ).round(3)

        df = df.sort_values(
            "Games",
            ascending=False
        ).reset_index(drop=True)

    return df


def create_overview(total_games, stats, missing):
    rows = []

    for category, counter in stats.items():
        observed = sum(counter.values())
        missing_count = missing[category]

        rows.append({
            "Category": category,
            "Unique Values": len(counter),
            "Games With Value": observed,
            "Missing": missing_count,
            "Coverage %": round(
                observed / total_games * 100,
                3
            )
        })

    return pd.DataFrame(rows)


# ============================================================
# Save report
# ============================================================

def save_report(total_games, stats, missing):
    OUTPUT_DIR.mkdir(exist_ok=True)

    overview = create_overview(
        total_games,
        stats,
        missing
    )

    # --------------------------------------------------------
    # Overview
    # --------------------------------------------------------

    overview.to_csv(
        OUTPUT_DIR / "category_overview.csv",
        index=False
    )

    # --------------------------------------------------------
    # Individual category CSVs
    # --------------------------------------------------------

    category_files = []

    for category, counter in stats.items():
        df = counter_to_dataframe(
            counter,
            category,
            total_games
        )

        filename = (
            category.lower()
            .replace(" ", "_")
            + ".csv"
        )

        path = OUTPUT_DIR / filename

        df.to_csv(
            path,
            index=False
        )

        category_files.append(path)

    # --------------------------------------------------------
    # Excel workbook
    # --------------------------------------------------------

    excel_path = OUTPUT_DIR / "dataset_recon.xlsx"

    with pd.ExcelWriter(
        excel_path,
        engine="openpyxl"
    ) as writer:

        overview.to_excel(
            writer,
            sheet_name="Overview",
            index=False
        )

        for category, counter in stats.items():
            df = counter_to_dataframe(
                counter,
                category,
                total_games
            )

            # Excel sheet names cannot exceed 31 characters.
            sheet_name = category[:31]

            df.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False
            )

    # --------------------------------------------------------
    # Human-readable text report
    # --------------------------------------------------------

    report_path = OUTPUT_DIR / "dataset_recon.txt"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write("LICHESS DATASET RECONNAISSANCE REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write(
            f"Total games: {total_games:,}\n\n"
        )

        f.write("CATEGORY OVERVIEW\n")
        f.write("-" * 80 + "\n")
        f.write(
            overview.to_string(index=False)
        )
        f.write("\n\n")

        for category, counter in stats.items():
            f.write("\n")
            f.write("=" * 80 + "\n")
            f.write(category.upper() + "\n")
            f.write("=" * 80 + "\n")

            df = counter_to_dataframe(
                counter,
                category,
                total_games
            )

            f.write(
                df.to_string(index=False)
            )

            f.write("\n")

    return excel_path, report_path


# ============================================================
# Main
# ============================================================

def main():
    total_games, stats, missing = scan_dataset(
        ZST_FILE
    )

    print()
    print("Creating reconnaissance reports...")

    excel_path, report_path = save_report(
        total_games,
        stats,
        missing
    )

    print()
    print("=" * 80)
    print("REPORTS READY")
    print("=" * 80)
    print(f"Excel report : {excel_path}")
    print(f"Text report  : {report_path}")
    print()
    print("Individual category CSVs are also available in:")
    print(f"  {OUTPUT_DIR}/")
    print("=" * 80)


if __name__ == "__main__":
    main()

