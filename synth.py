"""Speak a sentence with a trained checkpoint.

    python synth.py --ckpt acoustic.pt --vocoder vocoder.pt --text "नमस्ते" --out hello.wav
    python synth.py ... --text "[sad] म आउन सक्दिनँ। [happy] तर भोलि आउँछु!"

Tags: [neutral] [angry] [disgusted] [fearful] [happy] [sad] [surprised]. One lasts until the next.
"""
import argparse

import soundfile as sf
import torch

from swar.checkpoint import load
from swar.data import SR, mel_to_wav, split_styles, text_to_ids
from swar.model import AcousticModel
from swar.vocoder import Generator

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--ckpt", required=True)
parser.add_argument("--vocoder", help="vocoder checkpoint; without it the audio sounds robotic")
parser.add_argument("--text", required=True)
parser.add_argument("--out", default="out.wav")
parser.add_argument("--speed", type=float, default=1.0)
parser.add_argument("--steps", type=int, default=32, help="decoder refinement steps; more is slower")
parser.add_argument("--temperature", type=float, default=1.0, help="variation; lower is flatter")
args = parser.parse_args()

if args.steps < 1 or args.speed <= 0:
    parser.error("--steps must be at least 1 and --speed above 0")
try:
    parts = [(style, text_to_ids(text)) for style, text in split_styles(args.text)]
except ValueError as error:
    parser.error(str(error))
if not parts:
    parser.error("--text is empty")
model = AcousticModel()
step = load(args.ckpt, model=model)
load(args.ckpt, ema=model)  # the averaged weights, when the checkpoint has them
model.eval()
# each tagged part is spoken separately, then joined
mel = torch.cat([model.infer(torch.tensor(ids), args.speed, args.steps, args.temperature, style)
                 for style, ids in parts], dim=1)
if args.vocoder:
    generator = Generator()
    load(args.vocoder, generator=generator)
    with torch.no_grad():
        wav = generator.eval()(mel[None])[0]
else:
    print("no --vocoder given: using Griffin-Lim, which sounds robotic")
    wav = mel_to_wav(mel)
sf.write(args.out, (wav / wav.abs().max().clamp(min=1.0)).numpy(), SR)
print(f"wrote {args.out} (checkpoint step {step})")
