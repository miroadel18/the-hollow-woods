"""tools/prepare_sounds.py - turn the downloaded recordings (OpenGameArt, CC0) into the
game's sound files in resources/sounds/:

  wind.wav    30 s from a recorded winter storm, the two ends CROSS-FADED so it loops
  rumble.wav  a low rumble for the fog surge (looped the same way)
  gust.wav    a short gust, played now and then on top of the wind
  creak.wav   creaking wood (trees, the trailer)

Run once:  python3 tools/prepare_sounds.py   (the game falls back to synthesised
sounds for anything missing)."""
import os
import wave

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import numpy as np
import pygame

HERE = os.path.dirname(os.path.abspath(__file__))
SND = os.path.join(HERE, "..", "resources", "sounds")
RATE = 44100
pygame.mixer.init(RATE, -16, 2, 1024)


def load(name):
    a = pygame.sndarray.array(pygame.mixer.Sound(os.path.join(SND, name))).astype(np.float32) / 32768
    return a.mean(axis=1) if a.ndim == 2 else a


def loop(x, seconds, start, fade=3.0):
    """A seamless loop: take seconds+fade, then blend the tail into the head."""
    n, f = int(seconds * RATE), int(fade * RATE)
    seg = x[int(start * RATE): int(start * RATE) + n + f].copy()
    w = np.linspace(0, 1, f)
    seg[:f] = seg[:f] * w + seg[n:n + f] * (1 - w)
    return seg[:n]


def save(name, x, peak=0.8):
    x = x / (np.abs(x).max() + 1e-9) * peak
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(os.path.join(SND, name), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(RATE); f.writeframes(pcm.tobytes())
    print("wrote", name, "%.1f s" % (len(x) / RATE))


def quietest_window(x, seconds):
    """Start of the calmest stretch (a long steady wind, not the loudest storm blasts)."""
    n = int(seconds * RATE)
    env = np.convolve(np.abs(x[::441]), np.ones(100) / 100, mode="same")
    step = int(n / 441)
    best = min(range(0, len(env) - step, 50), key=lambda i: env[i:i + step].std() + 0.5 * env[i:i + step].mean())
    return best * 441 / RATE


storm = load("storm_arwen_2022.flac")
save("wind.wav", loop(storm, 30, quietest_window(storm, 33)), 0.7)
rumble = load("low-rumbling-176033.mp3")
save("rumble.wav", loop(rumble, 18, 1.0), 0.8)
save("gust.wav", load("x/wind/Wind2.ogg"), 0.8)
save("creak.wav", load("tree_creak_0.ogg"), 0.8)
