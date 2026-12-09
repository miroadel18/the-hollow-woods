"""sounds.py - every sound in the game is SYNTHESISED here with numpy (no files).

Building blocks:
  * shaped noise   - white noise -> FFT -> multiply by a filter curve -> inverse
                     FFT.  Noise made this way repeats perfectly, so it LOOPS
                     with no click (wind, the cape rustling, the fog's rumble).
  * oscillators    - sine waves with pitch and volume ENVELOPES (heartbeat,
                     the flames' chimes, the dragon's growl).
  * envelopes      - attack / decay curves that shape a sound in time.

Playback uses pygame.mixer.  Looping ambience plays on its own channels and
its volume follows the game (more wind and rumble in a fog surge, a heartbeat
that gets louder as a ghost comes close).  One-shot effects can be POSITIONAL:
louder when close, and panned left/right by where they are compared to the camera.

If there is no sound device (or pygame is missing) the game runs silently.
"""
import math
import os

import numpy as np

RATE = 44100


# ----------------------------------------------------------------------
# synthesis
# ----------------------------------------------------------------------
def shaped_noise(seconds, curve, rng):
    """Noise whose spectrum is curve(freq) (0..1).  Periodic: loops seamlessly."""
    n = int(seconds * RATE)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / RATE)
    out = np.fft.irfft(spec * curve(np.maximum(f, 1.0)), n)
    return out / (np.abs(out).max() + 1e-9)


def band(lo, hi, slope=2.0):
    """A soft band-pass curve between lo and hi Hz."""
    return lambda f: 1.0 / (1.0 + (lo / f) ** slope) / (1.0 + (f / hi) ** slope)


def env(n, attack, decay, sustain=0.0):
    """Attack (s) then exponential decay with time constant decay (s)."""
    t = np.arange(n) / RATE
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    d = sustain + (1 - sustain) * np.exp(-np.maximum(t - attack, 0) / max(decay, 1e-4))
    return a * d


def tone(freqs, seconds, rng=None, wobble=0.0):
    """Sum of sines; freqs can be numbers or arrays (a pitch that changes over time)."""
    n = int(seconds * RATE)
    out = np.zeros(n)
    for f in freqs:
        f = np.broadcast_to(np.asarray(f, float), (n,))
        if wobble:
            f = f * (1 + wobble * np.sin(np.arange(n) / RATE * 5.3))
        out += np.sin(2 * np.pi * np.cumsum(f) / RATE)
    return out / len(freqs)


def slow_lfo(n, rate, depth, phase=0.0):
    t = np.arange(n) / RATE
    return 1.0 - depth * (0.5 + 0.5 * np.sin(2 * np.pi * rate * t + phase))


def make_bank(seed=7):
    """All the game's sounds as float arrays in -1..1 (mono)."""
    rng = np.random.default_rng(seed)
    S = {}
    # --- loops (lengths chosen so the LFOs complete whole cycles: no seam) ---
    n = int(12 * RATE)
    # WIND: thin and high (low, broad noise that swells regularly sounds like waves on a beach).
    # The gusts follow a slow RANDOM curve (smoothed noise), never a regular rhythm.
    wind = shaped_noise(12, band(700, 3200, 1.6), rng)
    gust = shaped_noise(12, lambda f: 1.0 / (1.0 + (f / 0.35) ** 4), rng)     # very slow random wobble
    gust = 0.35 + 0.65 * (gust - gust.min()) / (gust.max() - gust.min())
    S["wind"] = wind * gust ** 2 * 0.7
    howl = shaped_noise(12, band(880, 960, 8.0), rng)                  # a thin whistle through the branches
    S["wind"] += howl * 0.35 * gust ** 4
    t = np.arange(n) / RATE
    drone = (np.sin(2 * np.pi * 55 * t) * 0.5 + np.sin(2 * np.pi * 55.25 * t) * 0.5      # slow beating
             + 0.35 * np.sin(2 * np.pi * 82.5 * t) * slow_lfo(n, 1 / 6, 0.8))
    S["drone"] = drone * 0.5 + shaped_noise(12, band(30, 120, 2.0), rng) * 0.4
    S["rumble"] = shaped_noise(12, band(25, 90, 2.0), rng) * slow_lfo(n, 1 / 4, 0.5)
    n2 = int(4 * RATE)
    S["cloth"] = shaped_noise(4, band(500, 3500, 1.2), rng) * slow_lfo(n2, 1.0, 0.6) * 0.6

    # --- one-shots ---
    m = int(2.6 * RATE)
    growl_f = 70 + 40 * np.exp(-np.arange(m) / RATE * 1.2)
    growl = tone([growl_f, growl_f * 1.5, growl_f * 2.01], 2.6, wobble=0.04)
    growl = np.tanh(growl * 3.0)                                     # distortion: rough, animal
    roar = growl * 0.6 + shaped_noise(2.6, band(150, 1800, 1.5), rng) * 0.6
    S["roar"] = roar * env(m, 0.25, 0.9, 0.15) * slow_lfo(m, 11, 0.35)

    # a ghost's long, slow exhale: breath noise with a soft formant that drifts down in pitch;
    # one smooth swell, no flutter (the old tremolo sounded like ticking)
    m = int(2.8 * RATE)
    breath = shaped_noise(2.8, band(1500, 5500, 1.6), rng)
    formant = shaped_noise(2.8, band(550, 900, 4.0), rng)
    swell = np.sin(np.linspace(0, np.pi, m)) ** 1.6
    S["whisper"] = (breath * 0.55 + formant * 0.45) * swell
    # wading: water sloshing round the legs (low noise, a bubbly wobble, a soft attack)
    m = int(0.6 * RATE)
    water = shaped_noise(0.6, band(180, 1400, 1.5), rng)
    bubbles = 0.7 + 0.3 * np.sin(np.cumsum(np.full(m, 2 * np.pi * 14 / RATE)) + rng.uniform(0, 6))
    S["slosh"] = water * bubbles * env(m, 0.06, 0.18) * 0.8

    # the flame flees: a breath sucked in BACKWARDS (a swell that cuts off) over a low,
    # out-of-tune cluster that slides down - uneasy, not cheerful
    m = int(1.6 * RATE)
    breath = shaped_noise(1.6, band(900, 5000, 1.4), rng) * env(m, 0.01, 0.35)[::-1]
    slide = np.linspace(1.0, 0.82, m)
    cluster = tone([92 * slide, 97.5 * slide, 138 * slide], 1.6, wobble=0.02) * env(m, 0.15, 0.6)
    S["flee"] = np.tanh(breath * 0.9 + cluster * 0.9)
    m = int(2.2 * RATE)
    chime = tone([523.3, 659.3, 784.0, 1046.5], 2.2)
    S["chime"] = chime * env(m, 0.01, 0.8) + tone([2093], 2.2) * env(m, 0.01, 0.2) * 0.3
    m = int(0.8 * RATE)
    S["jump"] = shaped_noise(0.8, band(600, 2500, 1.5), rng) * env(m, 0.02, 0.15) * 0.5

    # SWOOSH: the "vampire dash" - a fast whoosh past your ears when you break into a run.
    # Noise through a band-pass whose centre sweeps from high to low (built in short slices).
    m = int(0.7 * RATE)
    w = np.zeros(m)
    base = rng.standard_normal(m)
    spec_f = np.fft.rfftfreq(2048, 1 / RATE)
    for k, start in enumerate(range(0, m - 2048, 512)):
        u = start / m
        centre = 4200 * (1 - u) + 500 * u
        seg = np.fft.rfft(base[start:start + 2048]) * band(centre * 0.6, centre * 1.6, 3.0)(np.maximum(spec_f, 1))
        w[start:start + 2048] += np.fft.irfft(seg, 2048) * np.hanning(2048)
    w /= np.abs(w).max() + 1e-9
    S["swoosh"] = w * env(m, 0.12, 0.18)

    # the gate: iron clanks (inharmonic partials) in a quick shaking series
    m = int(1.7 * RATE)
    gate = np.zeros(m)
    clank = (tone([210, 347, 590, 913, 1410], 0.6) * env(int(0.6 * RATE), 0.002, 0.12)
             + shaped_noise(0.6, band(800, 5000), rng) * env(int(0.6 * RATE), 0.001, 0.02))
    for k in range(9):
        i = int((k * 0.16 + rng.uniform(0, 0.04)) * RATE)
        gate[i:i + len(clank)] += clank[:m - i] * (1.0 - k * 0.08)
    S["gate"] = gate

    # the trailer: a wheel over a rail joint (metallic click + a low knock), and old wood creaking
    m = int(0.18 * RATE)
    S["clack"] = (tone([1800, 2650, 4100], 0.18) * env(m, 0.001, 0.012) * 0.5
                  + shaped_noise(0.18, band(2000, 8000), rng) * env(m, 0.001, 0.006) * 0.4
                  + tone([85, 170], 0.18) * env(m, 0.001, 0.035))
    m = int(1.1 * RATE)
    stick = shaped_noise(1.1, lambda f: 1.0 / (1.0 + (f / 25.0) ** 4), rng)      # stick-slip: rough pulses
    stick = np.clip(stick, 0, None) ** 2
    creak_f = 150 + 25 * np.sin(np.arange(m) / RATE * 7.0)
    saw = np.mod(np.cumsum(creak_f) / RATE, 1.0) * 2 - 1
    S["creak"] = saw * stick / (stick.max() + 1e-9) * env(m, 0.05, 0.5) * 0.8

    # wheels SCREECHING on the rail in a sharp curve: a high squeal that wavers + grinding noise
    m = int(1.6 * RATE)
    f = 2300 + 260 * np.sin(np.arange(m) / RATE * 9.0) + 120 * np.sin(np.arange(m) / RATE * 23.0)
    squeal = tone([f, f * 1.505], 1.6) * 0.6 + shaped_noise(1.6, band(2500, 7000, 2.0), rng) * 0.5
    S["screech"] = squeal * env(m, 0.08, 0.7, 0.3) * slow_lfo(m, 6.0, 0.4)

    m = int(0.5 * RATE)
    S["pop"] = shaped_noise(0.5, band(1500, 8000), rng) * env(m, 0.001, 0.05) + tone([1200], 0.5) * env(m, 0.001, 0.03) * 0.4

    m = int(4.0 * RATE)
    swell = env(m, 2.0, 1.5)
    S["surge"] = (shaped_noise(4, band(30, 200), rng) * 0.8 + shaped_noise(4, band(300, 1200), rng) * 0.3) * swell

    m = int(1.0 * RATE)
    hit = shaped_noise(1.0, band(200, 4000, 1.2), rng) * env(m, 0.005, 0.25)
    S["hit"] = np.tanh((hit + tone([45, 90], 1.0) * env(m, 0.002, 0.2)) * 2.0) * 0.8

    m = int(3.0 * RATE)
    S["scream"] = np.tanh(tone([np.linspace(900, 300, m), np.linspace(1350, 450, m)], 3.0, wobble=0.06) * 2.5) \
        * env(m, 0.05, 0.9) * 0.5 + shaped_noise(3.0, band(1500, 7000), rng) * env(m, 0.05, 0.6) * 0.3
    return S


# ----------------------------------------------------------------------
# playback
# ----------------------------------------------------------------------
LOOPS = ("wind", "drone", "rumble", "cloth", "fire", "castle",
         "ride_rails", "ride_creak", "ride_wind", "ride_hum")          # (the ride's own: Miro's picks, 9 Dec)
RIDE = ("ride_rails", "ride_creak", "ride_wind", "ride_hum", "ride_crack", "ride_collapse", "ride_roar",
        "ride_scream", "ride_whisper")


class Audio:
    def __init__(self):
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame
        self.pg = pygame
        pygame.mixer.pre_init(RATE, -16, 2, 1024)
        pygame.mixer.init()
        pygame.mixer.set_num_channels(24)
        pygame.mixer.set_reserved(len(LOOPS) + 1)       # + the spirit's VOICE, which nothing may steal
        self.voice = pygame.mixer.Channel(len(LOOPS))
        bank = make_bank()
        # REAL RECORDINGS replace synthesised sounds when they are there
        # (resources/sounds, made by tools/prepare_sounds.py from CC0 recordings)
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "sounds")
        for name in ("wind", "rumble", "creak", "gust", "whisper", "roar", "swoosh", "hit", "chime",
                     "gate", "screech", "fire", "castle") + RIDE:
            path = os.path.join(folder, name + ".wav")
            if os.path.exists(path):
                import wave
                with wave.open(path) as f:
                    data = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768
                bank[name] = data
        for name in ("fire", "castle") + RIDE:          # recordings only: silent if missing
            bank.setdefault(name, np.zeros(RATE, np.float32))
        self.sounds = {name: self._to_sound(data) for name, data in bank.items()}
        self.loop_channels = {}
        for k, name in enumerate(LOOPS):
            ch = pygame.mixer.Channel(k)
            ch.play(self.sounds[name], loops=-1)
            ch.set_volume(0.0)
            self.loop_channels[name] = ch
        self.loop_vol = {name: 0.0 for name in LOOPS}

    def _to_sound(self, mono):
        a = np.clip(mono, -1, 1)
        stereo = np.ascontiguousarray(np.column_stack([a, a]) * 32000).astype(np.int16)
        return self.pg.sndarray.make_sound(stereo)

    def set_loop(self, name, volume, dt, speed=1.5):
        """Glide a loop's volume towards 'volume' (no sudden jumps)."""
        v = self.loop_vol[name]
        v += (volume - v) * min(1.0, dt * speed)
        self.loop_vol[name] = v
        self.loop_channels[name].set_volume(max(0.0, min(1.0, v)))

    def play(self, name, volume=1.0, pos=None, listener=None, yaw=0.0):
        """One-shot sound.  With pos + listener: quieter far away, panned left/right."""
        snd = self.sounds.get(name)
        if snd is None:
            return
        ch = self.pg.mixer.find_channel(True)
        if ch is None:
            return
        left = right = volume
        if pos is not None and listener is not None:
            dx, dz = pos.x - listener.x, pos.z - listener.z
            dist = math.hypot(dx, dz)
            fall = 1.0 / (1.0 + (dist / 10.0) ** 2)
            # which side is it on? (the camera's right vector is (-cos yaw, sin yaw))
            side = (dx * -math.cos(yaw) + dz * math.sin(yaw)) / max(dist, 1e-3)
            left = volume * fall * min(1.0, 1.0 - side * 0.7)
            right = volume * fall * min(1.0, 1.0 + side * 0.7)
        ch.play(snd)
        ch.set_volume(max(0.0, min(1.0, left)), max(0.0, min(1.0, right)))

    def stop_all(self):
        self.pg.mixer.stop()
