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
            # 4 threads: the M4 keeps its other cores for the game, so frames do not stutter
            self._whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8", cpu_threads=4)
        except Exception as e:                       # not installed / no download: typing still works
            self._whisper = None
            self.error = "speech: %s" % type(e).__name__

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
        self._voice_q.put(text)

    def _voice_worker(self):
        """macOS 'say' -> a WAV file -> deeper, slower, with an echo -> the game's mixer."""
        while True:
            text = self._voice_q.get()
            try:
                audio = self._render(text)
                if audio is None:
                    continue
                a = self.game.audio
                if a is None:
                    continue
                while time.time() < self.speaking_until:        # one sentence after another
                    time.sleep(0.05)
                snd = a._to_sound(audio)
                ch = a.pg.mixer.find_channel(True)
                if ch is not None:
                    ch.play(snd); ch.set_volume(0.95)
                self.speaking_until = time.time() + len(audio) / 44100.0
            except Exception as e:
                self.error = "voice: %s" % type(e).__name__

    def _render(self, text):
        clean = re.sub(r"[*_\"]", "", text)
        fd, path = tempfile.mkstemp(suffix=".wav"); os.close(fd)
        try:
            subprocess.run(["say", "-v", VOICE, "-r", str(VOICE_RATE), "-o", path,
                            "--file-format=WAVE", "--data-format=LEI16@22050", clean],
                           check=True, timeout=20, capture_output=True)
            with wave.open(path) as f:
                rate = f.getframerate()
                x = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768
        except Exception as e:
            self.error = "voice: %s" % type(e).__name__
            return None
        finally:
            try: os.remove(path)
            except OSError: pass
        # to 44.1 kHz, PITCHED DOWN (played slower: deeper and more drawn out)
        n_out = int(len(x) * (44100.0 / rate) / PITCH)
        y = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)
        # a soft, low whisper-double under the voice and a few echoes: far away, in the head
        out = np.concatenate([y, np.zeros(int(1.2 * 44100), np.float32)])
        for delay, g in ((0.045, 0.35), (0.11, 0.25), (0.23, 0.18), (0.41, 0.11), (0.7, 0.06)):
            d = int(delay * 44100)
            out[d:d + len(y)] += y * g
        return out / (np.abs(out).max() + 1e-6) * 0.85
