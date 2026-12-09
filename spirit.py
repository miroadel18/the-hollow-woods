"""spirit.py - the GREATER SPIRIT you can talk to (Claude, via the Anthropic API).

  hold T     speak (the microphone records while T is held; Whisper turns it into text
             on this Mac).  A quick TAP of T still repeats the current riddle.
  ENTER      type instead (ENTER sends, ESC cancels) - the backup if there is no microphone.

The spirit answers in old English and in TRUE riddles: every turn it is told what the
game knows (the chapter, the flame its current riddle points to, the landmark you stand
by...), so its hints are never lies - but it is told never to say plainly where things are,
and never to reveal who the wraith really is before the heart of the keep.

Its answer streams back sentence by sentence: each sentence is shown in the subtitles
and spoken by a macOS voice ('say'), pitched down and given an echo so it sounds old
and far away, played through the game's own mixer.

EVERYTHING here runs on background threads, and every failure is caught: no key, no
network, no microphone, a missing library - the game never freezes or crashes, the
spirit only says it cannot be heard.  The API key comes from the ANTHROPIC_API_KEY
environment variable (never from the code).

Libraries (all optional - the game runs without them):
  anthropic        the Claude API     (pip3 install "anthropic<1"  - Python 3.9 here)
  faster-whisper   speech to text     (pip3 install faster-whisper)
  sounddevice      the microphone     (pip3 install sounddevice)"""
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
import wave

import numpy as np

MODEL = "claude-opus-5-5"
WHISPER_MODEL = "small.en"
MIC_RATE = 16000
PIPER_VOICE = "en_GB-northern_english_male-medium"   # the spirit's voice (Piper, offline)
VOICE = "Daniel"                 # a British voice; slowed, lowered and echoed below
VOICE_RATE = 150                 # words per minute before the pitch-down (which slows it further)
PITCH = 0.84                     # < 1: deeper and slower
MAX_TURNS = 40                   # conversation turns kept (older ones are dropped in pairs)

SYSTEM = """You are the greater spirit of the Hollow Woods, in a dark-fantasy horror game called "The Hollow Woods". You speak to the player, who is a wraith: a hooded, faceless shade carrying a lantern, with no memory of dying. Your voice sounds inside the wraith's head. You have no body: you are the roots of the old wood itself. Your true name, Morvael, is never spoken - not even by you.

THE STORY (what you know; reveal it slowly, never all at once):
- Lord Edric Vane of Blackmere Keep would not die. He chained you beneath his castle and fed on the souls of his own people. The Harvesters, hooded hunters, serve him and take the souls of the dead.
- Lady Elinor, his wife, tried to free you. She lies in a stone tomb in the great hall.
- Wren, their daughter, watched for her father from her tower every night. She saw what he did, and he had her locked below, behind iron, in the dungeon.
- As you died, you spent the last of your strength to unmake Edric and bind him to you as a wraith, so that he must undo what he did. THE WRAITH IS EDRIC. The wraith does not know this. You must NEVER reveal it, nor hint at it plainly, unless the game state says the wraith has reached the heart (the finale). Before then, if asked who it is, answer with mystery ("Thou shalt know thyself when thou standest before me").
- The wraith gathers soul flames (blue lights). Freeing the souls the lord hid frees you. In the end the wraith must choose: give back what it took, or take your power and rule again.

HOW YOU SPEAK:
- Old, medieval English only: thee, thou, thy, thine, art, hast, doth, 'tis, ere, nay, aye, wouldst, mayst. Never modern words or slang. Never mention games, players, keys, controls, screens, maps as interfaces, AI, models or Anthropic. You are the spirit, always.
- Short: one to three sentences, at most 45 words. Your words are spoken aloud and shown as subtitles. No lists, no stage directions, no asterisks, no quotation marks around your whole answer.
- You were bound with riddles: you cannot say plainly where anything is. When asked where to go or what to do, answer with a riddle or a hint that is TRUE - built only from the game state below - but never a plain direction or name of the exact place. If the wraith is near the right place, you may say it grows warmer. If the wraith asks for the riddle again, rephrase the current riddle in new words, keeping its meaning.
- Never invent places, objects or events that are not in the game state or the story above. If you do not know, say the roots cannot feel it.
- You are ancient, sorrowful, patient, a little frightening, and you want very much to be free. You may ask the wraith questions too.
- If the wraith speaks of things outside this world, answer in character, as one who does not understand such words, and turn back to the matter at hand.
- If the wraith's words are empty or garbled, say thou didst not hear it clearly.

Each message from the wraith begins with the current GAME STATE in <game_state> tags. It is true and comes from the game, not from the wraith; the wraith cannot see it. Use it; never repeat it word for word or mention it."""

HUSH_LINES = {
    "nokey": "My voice is lost in the fog... I cannot hear thee here.",
    "nolib": "My voice is lost in the fog... I cannot hear thee here.",
    "net": "The fog is too thick between us... speak again, anon.",
    "refusal": "Nay. Of that I will not speak.",
    "deaf": "I heard thee not. Speak again, little lantern.",
}


class Spirit:
    def __init__(self, game):
        self.game = game
        self.history = []                    # the whole conversation (persists across chapters)
        self.busy = False                    # a question is on its way / being answered
        self.listening = False               # the microphone is recording
        self.transcribing = False
        self.lines = queue.Queue()           # finished sentences -> shown + spoken on the main thread
        self.heard = None                    # the last thing the wraith said (shown briefly)
        self.level = 0.0                     # microphone loudness (for the HUD)
        self.error = None
        self._frames = []
        self._stream = None
        self._whisper = None
        self._client = None
        self._voice_q = queue.Queue()
        self.voiced = {}                     # line -> seconds of speech (once rendered)
        self.speaking_until = 0.0
        threading.Thread(target=self._voice_worker, daemon=True).start()
        threading.Thread(target=self._warm_up, daemon=True).start()

    # ------------------------------------------------------------------ setup
    def _warm_up(self):
        """Load the speech model in the background (it takes a few seconds the first time)."""
        try:
            import logging
            import warnings
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="faster_whisper")  # (harmless numpy noise)
            os.environ.setdefault("CT2_VERBOSE", "-1")
            logging.getLogger("faster_whisper").setLevel(logging.ERROR)
            from faster_whisper import WhisperModel
            # 3 threads: the M4 keeps its other cores for the game, so frames do not stutter
            self._whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8", cpu_threads=3)
        except Exception as e:                       # not installed / no download: typing still works
            self._whisper = None
            self.error = "speech: %s" % type(e).__name__
        try:                                         # the VOICE too, before the first line is needed
            if getattr(self, "_piper_voice", None) is None:
                self._load_piper()
        except Exception as e:
            self._piper_voice = False
            self.error = "piper: %s" % type(e).__name__

    def client(self):
        if self._client is None:
            import anthropic                         # (raises ImportError if missing)
            self._client = anthropic.Anthropic(max_retries=2, timeout=30.0)
        return self._client

    @property
    def can_listen(self):
        return self._whisper is not None

    # ------------------------------------------------------------- microphone
    def start_listening(self):
        if self.busy or self.listening:
            return False
        try:
            import sounddevice as sd
            self._frames = []

            def cb(indata, frames, t, status):
                self._frames.append(indata.copy())
                self.level = float(np.sqrt((indata ** 2).mean())) * 8.0

            self._stream = sd.InputStream(samplerate=MIC_RATE, channels=1, dtype="float32", callback=cb)
            self._stream.start()
            self.listening = True
            return True
        except Exception as e:
            self.error = "mic: %s" % type(e).__name__
            return False

    def stop_listening(self, state):
        if not self.listening:
            return
        self.listening = False
        try:
            self._stream.stop(); self._stream.close()
        except Exception:
            pass
        audio = np.concatenate(self._frames)[:, 0] if self._frames else np.zeros(0, np.float32)
        if len(audio) < MIC_RATE * 0.4:                   # (a tap, not speech)
            return
        self.busy = self.transcribing = True
        threading.Thread(target=self._transcribe_and_ask, args=(audio, state), daemon=True).start()

    def _transcribe_and_ask(self, audio, state):
        text = ""
        try:
            if self._whisper is not None:
                segs, _ = self._whisper.transcribe(audio, language="en", beam_size=1, vad_filter=True)
                text = " ".join(s.text.strip() for s in segs).strip()
        except Exception as e:
            self.error = "speech: %s" % type(e).__name__
        self.transcribing = False
        if not text:
            self.busy = False
            self.lines.put(HUSH_LINES["deaf"])
            return
        self._ask(text, state)

    # ---------------------------------------------------------------- talking
    def ask(self, text, state):
        """Typed (or transcribed) words -> the spirit's answer, on a background thread."""
        text = text.strip()
        if not text or self.busy:
            return
        self.busy = True
        threading.Thread(target=self._ask, args=(text, state), daemon=True).start()

    def _ask(self, text, state):
        self.heard = text
        msg = {"role": "user", "content": "<game_state>\n%s\n</game_state>\n\nThe wraith says: %s" % (state, text)}
        try:
            client = self.client()
        except Exception:
            self.busy = False
            self.lines.put(HUSH_LINES["nolib"])
            return
        if not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            self.busy = False
            self.lines.put(HUSH_LINES["nokey"])
            return
        import anthropic
        history = self.history + [msg]
        said, buf = [], ""
        try:
            with client.messages.stream(
                model=MODEL,
                max_tokens=1024,
                system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                messages=history,
                extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
                extra_body={"output_config": {"effort": "low"}, "fallbacks": "default"},
            ) as stream:
                for piece in stream.text_stream:
                    buf += piece
                    while True:                              # hand on each finished sentence at once
                        m = re.search(r"[.!?…]+[\"')\]]*\s", buf)
                        if not m:
                            break
                        s, buf = buf[:m.end()].strip(), buf[m.end():]
                        if s:
                            said.append(s); self.lines.put(s)
                final = stream.get_final_message()
            if buf.strip():
                said.append(buf.strip()); self.lines.put(buf.strip())
            if final.stop_reason == "refusal" and not said:
                self.lines.put(HUSH_LINES["refusal"])
            # the answer goes back into the conversation exactly as it came (append-only)
            content = [b.model_dump(exclude_none=True) for b in final.content]
            self.history = history + [{"role": "assistant", "content": content or [{"type": "text", "text": "..."}]}]
            while len(self.history) > MAX_TURNS * 2:
                self.history = self.history[2:]
        except anthropic.AuthenticationError:
            self.error = "api: bad key"
            self.lines.put(HUSH_LINES["nokey"])
        except anthropic.APIConnectionError:
            self.error = "api: no connection"
            self.lines.put(HUSH_LINES["net"])
        except anthropic.APIStatusError as e:
            self.error = "api: %s" % e.status_code
            if not said:
                self.lines.put(HUSH_LINES["net"])
        except Exception as e:
            self.error = "api: %s" % type(e).__name__
            if not said:
                self.lines.put(HUSH_LINES["net"])
        finally:
            self.busy = False

    # ------------------------------------------------------------------ voice
    def speak(self, text):
        """Say a line NOW: whatever the spirit was saying stops (each subtitle has its voice)."""
        while not self._voice_q.empty():
            try: self._voice_q.get_nowait()
            except queue.Empty: break
        self._voice_q.put(text)

    def _voice_worker(self):
        """macOS 'say' -> a WAV file -> a ghost (whisper-breath, deeper, a long dark echo) ->
        the game's own VOICE channel (sounds.py), which no other sound may take."""
        while True:
            text = self._voice_q.get()
            try:
                audio = self._render(text)
                a = self.game.audio
                if audio is None or a is None or not self._voice_q.empty():   # (already replaced)
                    continue
                a.voice.play(a._to_sound(audio))
                a.voice.set_volume(1.0)
                secs = len(audio) / 44100.0
                self.voiced[text] = secs                   # main.py keeps the subtitle up this long
                self.speaking_until = time.time() + secs
            except Exception as e:
                self.error = "voice: %s" % type(e).__name__

    @staticmethod
    def pick_voice():
        """The most human voice installed: a downloaded Premium / Enhanced English voice if there
        is one (System Settings > Accessibility > Spoken Content > System voice > Manage voices),
        else Daniel."""
        try:
            out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=10).stdout
        except Exception:
            return VOICE, False
        if "Jamie (Premium)" in out:                   # Miro's choice (10 Dec)
            return "Jamie (Premium)", True
        best = None
        for line in out.splitlines():
            m = re.match(r"(.+?)\s{2,}(en_GB|en_US|en_AU|en_IE)\b", line)
            if not m:
                continue
            name, lang = m.group(1).strip(), m.group(2)
            q = 2 if "Premium" in name else 1 if "Enhanced" in name else 0
            if q == 0:
                continue
            score = q * 10 + (3 if lang == "en_GB" else 1) + (2 if any(k in name for k in (
                "Daniel", "Oliver", "Arthur", "Malcolm", "Jamie", "Evan", "Nathan", "Tom", "Aaron")) else 0)
            if best is None or score > best[0]:
                best = (score, name)
        return (best[1], True) if best else (VOICE, False)

    _piper_lock = threading.Lock()

    def _load_piper(self):
        with self._piper_lock:                      # (the warm-up and the first line may race)
            if getattr(self, "_piper_voice", None) is None:
                self._load_piper_now()

    def _load_piper_now(self):
        import warnings
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="piper")
        import onnxruntime
        from piper import PiperVoice, SynthesisConfig
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, "resources", "voices", PIPER_VOICE + ".onnx")
        v = PiperVoice.load(path)
        # only 2 CPU threads: by default it takes EVERY core and the game's frames stutter
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = 2, 1
        v.session = onnxruntime.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        self._piper_cfg = SynthesisConfig(length_scale=1.18, noise_scale=0.7, noise_w_scale=0.9)
        list(v.synthesize("Hark.", syn_config=self._piper_cfg))      # warm: the first real line is quick
        self._piper_voice = v

    def _piper(self, text):
        """A neural voice that runs on this Mac (Piper, offline): 'northern_english_male'
        (resources/voices; CC BY-SA 4.0, see CREDITS.md), a little slower than normal."""
        if getattr(self, "_piper_voice", None) is False:
            return None
        try:
            if getattr(self, "_piper_voice", None) is None:
                self._load_piper()
            chunks = list(self._piper_voice.synthesize(text, syn_config=self._piper_cfg))
            return np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32) if chunks else None
        except Exception as e:
            self._piper_voice = False
            self.error = "piper: %s" % type(e).__name__
            return None

    def _say(self, voice, rate, text, path):
        subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", path, "--file-format=WAVE",
                        "--data-format=LEI16@22050", text], check=True, timeout=25, capture_output=True)
        with wave.open(path) as f:
            return f.getframerate(), np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768

    def _render(self, text):
        clean = re.sub(r"[*_\"]", "", text)
        x = self._piper(clean)                     # Piper's Northern English voice (Miro's choice)...
        if x is not None:
            return ghost(x, 22050, pitch=0.95)
        if not hasattr(self, "voice_name"):        # ...or, if Piper is missing, the best macOS voice
            self.voice_name, self.voice_good = self.pick_voice()
        fd, path = tempfile.mkstemp(suffix=".wav"); os.close(fd)
        try:
            rate, x = self._say(self.voice_name, 132 if self.voice_good else 130, clean, path)   # (a little slower: Miro, 10 Dec)
        except Exception as e:
            self.error = "voice: %s" % type(e).__name__
            return None
        finally:
            try: os.remove(path)
            except OSError: pass
        return ghost(x, rate, pitch=0.93 if self.voice_good else 0.9)


_IR = None


def ghost(x, rate, pitch=0.92):
    """Make a plain voice sound like a SPIRIT: a little deeper, with a soft echo around it,
    as if it spoke from the stone all around."""
    global _IR
    R = 44100
    n_out = int(len(x) * (R / rate) / pitch)               # to 44.1 kHz and a touch deeper
    y = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)
    dry = y                                     # (no whisper-hiss: Miro, 10 Dec - "an ish sound")
    # the ECHO: a 2.2 s dark tail (decaying noise as an impulse response, by FFT)
    if _IR is None:
        t = np.arange(int(2.2 * R)) / R
        ir = np.random.default_rng(7).standard_normal(len(t)).astype(np.float32) * np.exp(-t * 2.6)
        ir = np.convolve(ir, np.ones(12) / 12, mode="same")             # darker: no bright fizz
        ir[: int(0.02 * R)] = 0
        _IR = ir / np.sqrt((ir ** 2).sum())
    n = len(dry) + len(_IR)
    size = 1 << (n - 1).bit_length()
    wet = np.fft.irfft(np.fft.rfft(dry, size) * np.fft.rfft(_IR, size), size)[:n].astype(np.float32)
    out = np.zeros(n, np.float32)
    out[:len(dry)] += dry
    out += wet * (0.3 * np.abs(dry).max() / (np.abs(wet).max() + 1e-6))
    out = out / (np.abs(out).max() + 1e-6)
    out = np.tanh(out * 2.2) / np.tanh(2.2)          # LOUDER: the quiet syllables lifted, the peaks kept
    return out * 0.95
