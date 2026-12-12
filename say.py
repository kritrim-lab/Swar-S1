"""Type Nepali, hear it. Each sentence plays while the next one is generated. Ctrl-D or Ctrl-C quits.
Emotion tags work within one line: [sad] ... [happy] ... (see synth.py); a new line starts neutral.

    python say.py                                    # models from v3/
    python say.py --ckpt acoustic_v2.pt --vocoder vocoder.pt --speed 1.1
"""
import argparse
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from swar.checkpoint import load
from swar.data import SR, split_styles, text_to_ids
from swar.model import AcousticModel
from swar.vocoder import Generator

PAUSE = 0.35  # seconds after each sentence: the training clips are trimmed, so the model adds none


def pieces(text):
    """Sentences, punctuation kept so the model still pauses. A "." only counts before a space."""
    # shortcut: one long sentence is generated whole before it plays, split at commas if that drags
    return [p for p in re.split(r"""(?<=[।॥?!])(?![।॥?!."'”’)])\s*|(?<=\.)\s+""", text.strip()) if p]


def main(argv=None):
    here = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--ckpt", default=here / "v3/acoustic_v2.pt")
    parser.add_argument("--vocoder", default=here / "v3/vocoder.pt")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=32, help="decoder refinement steps; more is slower")
    parser.add_argument("--temperature", type=float, default=1.0, help="variation; lower is flatter")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.speed <= 0:
        parser.error("--steps must be at least 1 and --speed above 0")

    model, generator = AcousticModel(), Generator()
    step = load(args.ckpt, model=model)
    load(args.ckpt, ema=model)  # the averaged weights, when the checkpoint has them
    voice_step = load(args.vocoder, generator=generator)
    model.eval(), generator.eval()
    print(f"speech step {step}, vocoder step {voice_step}. Type Nepali and press Enter.")
    try:
        import readline  # noqa: F401  arrow keys and history at the prompt
    except ImportError:
        pass

    player = None
    with tempfile.TemporaryDirectory() as folder:
        try:
            while True:
                try:
                    sentences = [(style, s) for style, part in split_styles(input("> ")) for s in pieces(part)]
                    ids = [(style, text_to_ids(s)) for style, s in sentences]  # reject bad input before any sound
                except ValueError as error:
                    print(error)
                    continue
                for number, (style, sentence_ids) in enumerate(ids, 1):
                    started = time.time()
                    mel = model.infer(torch.tensor(sentence_ids), args.speed, args.steps, args.temperature, style)
                    with torch.no_grad():
                        wav = generator(mel[None])[0]
                    path = f"{folder}/{number}.wav"
                    wav = (wav / wav.abs().max().clamp(min=1.0)).numpy()
                    sf.write(path, np.pad(wav, (0, int(SR * PAUSE))), SR)
                    print(f"  {number}/{len(ids)} ready in {time.time() - started:.1f} s", flush=True)
                    if player:
                        player.wait()
                    player = subprocess.Popen(["pw-play", path])
                if player:
                    player.wait()
        except (EOFError, KeyboardInterrupt):
            print()
        finally:
            if player and player.poll() is None:
                player.terminate()  # no audio left playing after we quit


if __name__ == "__main__":
    main()
