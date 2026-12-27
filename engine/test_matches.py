"""
Cheap, Stockfish-free checks for the match-playing harness itself
(matches.py). The Stockfish-backed numbers (strength vs a rated
opponent, ACPL) are measured separately and reported in
METHODOLOGY.md -- they take real engine time, so they are not part of
this quick automated suite. Run with:

    .venv\\Scripts\\python.exe engine\\test_matches.py
"""

from matches import greedy_player, play_game, play_series, random_player, search_efficiency, turk_depth_player


def check_play_game_is_legal_and_terminates():
    print("Checking a baseline-vs-baseline game plays only legal moves and ends...")
    game = play_game(random_player, random_player, max_plies=200)
    assert game["result"] in ("1-0", "0-1", "1/2-1/2")
    assert game["plies"] <= 200
    print(f"  OK  result={game['result']}  plies={game['plies']}")


def check_greedy_beats_random():
    print("Checking greedy reliably beats random over a short series...")
    series = play_series(greedy_player, random_player, games=4, max_plies=100, verbose=False)
    assert series["wins"] >= 3, (
        f"Expected greedy to win almost every game against random, got "
        f"{series['wins']}W {series['draws']}D {series['losses']}L"
    )
    print(f"  OK  greedy: {series['wins']}W {series['draws']}D {series['losses']}L / 4")


def check_turk_beats_greedy():
    print("Checking a shallow Turk search reliably beats greedy over a short series...")
    series = play_series(turk_depth_player(3), greedy_player, games=4, max_plies=100, verbose=False)
    assert series["wins"] >= 3, (
        f"Expected depth-3 Turk to win almost every game against greedy, got "
        f"{series['wins']}W {series['draws']}D {series['losses']}L"
    )
    print(f"  OK  Turk(depth 3): {series['wins']}W {series['draws']}D {series['losses']}L / 4")


def check_search_efficiency_shape():
    print("Checking search_efficiency reports sensible numbers...")
    game = play_game(turk_depth_player(2), random_player, max_plies=40)
    stats = search_efficiency(game)
    assert stats["white"]["moves"] > 0
    assert stats["white"]["nodes_per_second"] > 0, "Turk's side should report a real node rate."
    assert stats["black"]["nodes_per_second"] == 0, "random_player reports no nodes, so this should be 0."
    print(f"  OK  white (Turk) nodes/sec={stats['white']['nodes_per_second']:.0f}, "
          f"black (random) nodes/sec={stats['black']['nodes_per_second']:.0f}")


if __name__ == "__main__":
    check_play_game_is_legal_and_terminates()
    check_greedy_beats_random()
    check_turk_beats_greedy()
    check_search_efficiency_shape()
    print("\nAll checks passed.")
