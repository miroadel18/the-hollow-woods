"""tools/spirit_test.py - ask the greater spirit one question, without starting the game.

    python3 tools/spirit_test.py "Where is the next soul hidden?"

Checks the API key (from ANTHROPIC_API_KEY; never printed), calls Claude exactly as the
game does, and prints the spirit's answer sentence by sentence and how long it took."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import spirit

key = os.environ.get("ANTHROPIC_API_KEY", "")
print("API key:", "found (%d characters)" % len(key) if key else "NOT FOUND - add it to ~/.zshrc and open a new terminal")


class FakeGame:
    audio = None


s = spirit.Spirit.__new__(spirit.Spirit)                 # (no voice / microphone threads for the test)
s.game, s.history, s.busy, s.heard, s.error, s._client = FakeGame(), [], False, None, None, None
import queue
s.lines = queue.Queue()
state = ("Chapter: Chapter II - The Frozen Mere.\nSoul flames found here: 0 of 3.\n"
         "The next soul is hidden at: bell. Your current riddle for it: \"It hath a tongue yet no mouth. "
         "It called the village unto prayer... and then unto the water. Stand beneath the voice that "
         "hangeth and singeth not, and look up into it.\"\nDistance from the wraith to it: 60 metres (far).\n"
         "The landmark nearest the wraith: pier.")
question = " ".join(sys.argv[1:]) or "Where is the next soul hidden? And who am I?"
print("The wraith says:", question)
t = time.time()
s._ask(question, state)
first = None
while not s.lines.empty():
    print("  SPIRIT:", s.lines.get())
print("took %.1f s" % (time.time() - t), "| error:", s.error)
