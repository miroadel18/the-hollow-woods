"""tools/prepare_ride_sounds.py - the trailer ride's own sounds (Miro's picks, 9 Dec).

CC0 recordings from Freesound (HQ previews, see CREDITS.md), downloaded into
resources/sounds/x/ride/, turned into resources/sounds/ride_*.wav:

  ride_rails.wav     wheels rolling on the rails (loop)            T4  538758 BaDoink
  ride_creak.wav     the old cart creaking (loop)                  K3  478667 DBlover
  ride_wind.wav      wind high in the mountains (loop)             N5  117611 swiftoid
  ride_crack.wav     the bridge's timbers cracking                 B3  444007 cfran789
  ride_collapse.wav  the bridge collapsing behind you              L1  653294 Osvoldon
  ride_roar.wav      the dragon                                    D3  85568  JoelAudio
  ride_hum.wav       Wren humming in the fog (a little reverb)     H2  648210 Sapereaudio
  ride_scream.wav    Wren's scream, far off in the fog surge       Y2  235592 tcrocker68
  ride_whisper.wav   ghost whispers in the fog                     Z4  316797 dimbark1

The ride's names are its own, so Chapters I-III keep their sounds.
Run once:  python3 tools/prepare_ride_sounds.py"""
import os
import wave

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import numpy as np
import pygame

HERE = os.path.dirname(os.path.abspath(__file__))
SND = os.path.join(HERE, "..", "resources", "sounds")
SRC = os.path.join(SND, "x", "ride")
RATE = 44100
pygame.mixer.init(RATE, -16, 2, 1024)


def load(name):
    a = pygame.sndarray.array(pygame.mixer.Sound(os.path.join(SRC, name + ".mp3"))).astype(np.float32) / 32768
    return a.mean(axis=1) if a.ndim == 2 else a


def loop(x, seconds, start, fade):
    """A seamless loop: take seconds+fade, then blend the tail into the head."""
    n, f = int(seconds * RATE), int(fade * RATE)
    seg = x[int(start * RATE): int(start * RATE) + n + f].copy()
    w = np.linspace(0, 1, f)
    seg[:f] = seg[:f] * w + seg[n:n + f] * (1 - w)
    return seg[:n]


def clip(x, start, seconds, fade_in=0.02, fade_out=0.3):
    seg = x[int(start * RATE): int((start + seconds) * RATE)].copy()
    a, b = int(fade_in * RATE), int(fade_out * RATE)
    if a: seg[:a] *= np.linspace(0, 1, a)
    if b: seg[-b:] *= np.linspace(1, 0, b)
    return seg


def rms_to(x, level):
    """Loops are matched by loudness (rms), not by their loudest moment."""
    return np.clip(x * (level / (np.sqrt((x ** 2).mean()) + 1e-9)), -0.95, 0.95)


def reverb(x, wet=0.35):
    """A few soft echoes, so the humming seems to come out of the fog."""
    out = np.concatenate([x, np.zeros(int(1.5 * RATE), np.float32)])
    for delay, g in ((0.07, 0.5), (0.13, 0.4), (0.21, 0.3), (0.34, 0.22), (0.55, 0.14), (0.8, 0.08)):
        d = int(delay * RATE)
        out[d:d + len(x)] += x * g * wet
    return out


def save(name, x, peak=0.8):
    x = x / (np.abs(x).max() + 1e-9) * peak
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(os.path.join(SND, name), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(RATE); f.writeframes(pcm.tobytes())
    print("wrote", name, "%.1f s" % (len(x) / RATE))


x = rms_to(loop(load("rails"), 4.3, 0.0, 0.5), 0.22); save("ride_rails.wav", x, np.abs(x).max())
x = rms_to(loop(load("creakloop"), 18.0, 1.0, 2.5), 0.18); save("ride_creak.wav", x, np.abs(x).max())
x = rms_to(loop(load("wind"), 28.0, 4.0, 3.0), 0.2); save("ride_wind.wav", x, np.abs(x).max())
save("ride_crack.wav", clip(load("crack"), 0.0, 7.9, 0.02, 0.6), 0.9)
save("ride_collapse.wav", clip(load("collapse"), 0.0, 3.4, 0.0, 1.0), 0.95)
save("ride_roar.wav", clip(load("roar"), 0.0, 2.3, 0.0, 0.4), 0.95)
save("ride_hum.wav", reverb(clip(load("hum"), 0.5, 19.0, 0.5, 1.5)), 0.6)
save("ride_scream.wav", reverb(clip(load("scream"), 0.0, 2.5, 0.0, 0.5), 0.5), 0.8)
save("ride_whisper.wav", clip(load("whisper"), 2.0, 14.0, 0.8, 1.5), 0.75)
