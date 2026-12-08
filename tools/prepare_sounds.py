"""tools/prepare_sounds.py - turn the downloaded recordings (OpenGameArt, CC0) into the
game's sound files in resources/sounds/:

  wind.wav    30 s from a recorded winter storm, the two ends CROSS-FADED so it loops
  rumble.wav  a low rumble for the fog surge (looped the same way)
  gust.wav    a short gust, played now and then on top of the wind
  creak.wav   creaking wood (trees, the trailer)
  whisper, roar, swoosh, hit, chime, gate, screech .wav   one-shots picked by Miro on
              Freesound (CC0 previews, see CREDITS.md), in x/picks/
  fire.wav    a crackling fire loop (torches, braziers)
  castle.wav  a dark, echoing dungeon ambience loop (Chapter III)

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
for out, src in (("gust.wav", "x/wind/Wind2.ogg"), ("creak.wav", "tree_creak_0.ogg")):
    if os.path.exists(os.path.join(SND, src)):          # (made once; skipped if the download is gone)
        save(out, load(src), 0.8)


# ---- Miro's picks (8 Dec): CC0 recordings from Freesound, in x/picks/ ----
def pick(code):
    return load(os.path.join("x", "picks", code + ".mp3"))


def clip(x, start, seconds, fade_in=0.02, fade_out=0.3):
    """A piece of a recording with soft ends (no clicks)."""
    seg = x[int(start * RATE): int((start + seconds) * RATE)].copy()
    a, b = int(fade_in * RATE), int(fade_out * RATE)
    if a: seg[:a] *= np.linspace(0, 1, a)
    if b: seg[-b:] *= np.linspace(1, 0, b)
    return seg


def rms_to(x, level):
    """Loops are matched by LOUDNESS (rms), not by their loudest crackle."""
    x = x * (level / (np.sqrt((x ** 2).mean()) + 1e-9))
    return np.clip(x, -0.95, 0.95)


save("whisper.wav", clip(pick("W1"), 0.0, 9.0, 0.3, 1.5), 0.75)
save("roar.wav", clip(pick("R3"), 0.0, 3.4, 0.01, 0.6), 0.9)
save("swoosh.wav", clip(pick("X2"), 0.6, 2.2, 0.05, 0.4), 0.85)
save("hit.wav", clip(pick("H3"), 0.0, 0.5, 0.0, 0.1), 0.9)
save("chime.wav", clip(pick("C2"), 0.0, 0.8, 0.0, 0.2), 0.7)
save("gate.wav", clip(pick("G1"), 0.0, 4.9, 0.01, 0.4), 0.85)
save("screech.wav", clip(pick("Q1"), 0.5, 5.2, 0.2, 0.8), 0.8)
fire = pick("F2")
x = rms_to(loop(fire, 20, 12.0), 0.22)
save("fire.wav", x, np.abs(x).max())
cave = pick("A2")
x = rms_to(loop(cave, 40, 14.0, 4.0), 0.2)
save("castle.wav", x, np.abs(x).max())
