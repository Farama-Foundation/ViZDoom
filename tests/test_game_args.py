# Tests setting, appending, and clearing custom game arguments.

import vizdoom as vzd


def test_game_args():
    print("Testing setting custom game arguments...")

    game = vzd.DoomGame()
    game.set_window_visible(False)

    args1 = "-deathmatch +timelimit 1 +sv_spawnfarthest 1"
    args2 = "+name ViZDoom +colorset 0"
    args_all = args1 + " " + args2

    game.set_game_args(args_all)
    assert (
        game.get_game_args() == args_all
    ), f"Game args not set correctly. Expected: {args_all}, Got: {game.get_game_args()}"

    game.clear_game_args()
    game.add_game_args(args1)
    game.add_game_args(args2)
    assert (
        game.get_game_args() == args_all
    ), f"Game args not set correctly. Expected: {args_all}, Got: {game.get_game_args()}"


def test_game_args_whitespace():
    game = vzd.DoomGame()
    game.set_game_args(" \t+name  Player\n\t+colorset 0  ")
    game.add_game_args("\n  \t")
    game.add_game_args("\t-timer  3\n")
    assert game.get_game_args() == "+name Player +colorset 0 -timer 3"
