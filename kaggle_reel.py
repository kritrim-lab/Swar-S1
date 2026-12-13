# Paste this whole file into one Kaggle notebook cell. GPU T4, Internet On, HF_TOKEN secret ticked. Safe to re-run.
# Attach the finished training notebook's output (Add Input). Makes the "human or AI?" reel audio: real
# recordings from the test set (never trained on) and the model speaking the same sentences.
import glob, json, os, subprocess, sys
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from IPython.display import Audio, display
from kaggle_secrets import UserSecretsClient

CLIPS = [   # real recordings in test shard 0
    "NEP_F_CONV_01544", "NEP_F_CONV_01471", "NEP_F_WIKI_03038",
    "NEP_F_NEWS_00742", "NEP_F_CONV_00571", "NEP_F_CONV_00427",
]
TAKES = 4
SPEEDS = [1.0, 0.95, 1.05, 1.0]   # per take: durations are deterministic, so equal speed means equal timing
# After listening, edit these and run again: (clip number, best take). Round 3 needs two takes.
ROUND1, ROUND2, ROUND3 = (6, 1), (2, 1), (5, 1, 2)
WANT_SPEECH, WANT_VOCODER = 215000, 160000   # only used to warn about an old checkpoint
code, out = "/tmp/Swar", "/kaggle/working/reel"

def run(*command, stdin=None):
    done = subprocess.run(command, input=stdin, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr[-3000:])
    return done.stdout.strip()

def furthest(name, want):   # torch stays out of the notebook kernel, so each step is read in a subprocess
    found = [p for root in ("/kaggle/input", "/kaggle/working")
             for p in glob.glob(f"{root}/**/{name}", recursive=True)]
    assert found, f"{name} not found: attach the training notebook's output"
    read = "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=True)['step'])"
    steps = {p: int(run(sys.executable, "-c", read, p)) for p in found}
    best = max(steps, key=steps.get)
    print(f"{name}: step {steps[best]} from {best}")
    if steps[best] < want:
        print(f"  WARNING: expected step {want}. Is the newest training output attached?")
    return best

if os.path.isdir(code):
    run("git", "-C", code, "pull")
else:
    run("git", "clone", "https://github.com/kritrim-lab/Swar-S1.git", code)
assert '"ema"' in open(f"{code}/swar/checkpoint.py", encoding="utf-8").read(), "old code: push first"
acoustic, vocoder = furthest("acoustic_v2.pt", WANT_SPEECH), furthest("vocoder.pt", WANT_VOCODER)

os.makedirs(out, exist_ok=True)
texts = {}
fs = HfFileSystem(token=UserSecretsClient().get_secret("HF_TOKEN").strip())
with fs.open("datasets/ai4bharat/Rasa/Nepali/test-00000-of-00007.parquet", "rb") as handle:
    file = pq.ParquetFile(handle)
    for group in range(file.num_row_groups):
        rows = file.read_row_group(group, columns=["filename", "text"]).to_pylist()
        picks = [(i, r["filename"].removesuffix(".wav"), r["text"]) for i, r in enumerate(rows)
                 if r["filename"].removesuffix(".wav") in CLIPS]
        if picks:   # audio is large: read it only where a wanted clip is
            audio = file.read_row_group(group, columns=["audio"]).column("audio")
            for i, name, text in picks:
                texts[name] = " ".join(text.split())
                with open(f"{out}/{name}.orig.wav", "wb") as f:
                    f.write(audio[i].as_py()["bytes"])
missing = [c for c in CLIPS if c not in texts]
assert not missing, f"not found in the test shard: {missing}"

# real and AI get the same sample rate, edge trim and loudness: only the voice can give it away
MAKE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import soundfile as sf
import torch
import torchaudio
from swar.checkpoint import load
from swar.data import SR, text_to_ids
from swar.model import AcousticModel
from swar.vocoder import Generator

out, takes, speeds = sys.argv[4], int(sys.argv[5]), json.loads(sys.argv[6])
device = "cuda" if torch.cuda.is_available() else "cpu"
model, generator = AcousticModel(), Generator()
load(sys.argv[2], model=model)
load(sys.argv[2], ema=model)
load(sys.argv[3], generator=generator)
model.eval().to(device)
generator.eval().to(device)
print("spoke on", device)

def finish(wav, path):
    loud = (wav.abs() > 0.02 * wav.abs().max()).nonzero()
    pad = int(0.05 * SR)
    wav = wav[max(int(loud[0]) - pad, 0):int(loud[-1]) + pad]
    wav = wav * (0.07 / wav.pow(2).mean().sqrt())   # equal loudness
    if wav.abs().max() > 1:
        print("clipped peak in", path)
    sf.write(path, wav.clamp(-1, 1).numpy(), SR)
    return len(wav) / SR

for number, (name, text) in enumerate(json.load(sys.stdin), 1):
    real, rate = sf.read(f"{out}/{name}.orig.wav", dtype="float32", always_2d=True)
    real = torch.from_numpy(real.mean(axis=1))
    if rate != SR:
        real = torchaudio.functional.resample(real, rate, SR)
    lengths = [finish(real, f"{out}/{number}_real.wav")]
    for take in range(1, takes + 1):
        torch.manual_seed(take)
        mel = model.infer(torch.tensor(text_to_ids(text), device=device), speeds[take - 1])
        with torch.no_grad():
            wav = generator(mel[None])[0].cpu()
        lengths.append(finish(wav, f"{out}/{number}_ai_{take}.wav"))
    print(number, "seconds: real", round(lengths[0], 2), "AI", [round(x, 2) for x in lengths[1:]])
"""
print(run(sys.executable, "-c", MAKE, code, acoustic, vocoder, out, str(TAKES), json.dumps(SPEEDS),
          stdin=json.dumps([[c, texts[c]] for c in CLIPS])))
for c in CLIPS:
    os.remove(f"{out}/{c}.orig.wav")

for number, c in enumerate(CLIPS, 1):
    print(f"\n{number}. {texts[c]}\nreal human")
    display(Audio(f"{out}/{number}_real.wav"))
    for take in range(1, TAKES + 1):
        print("AI take", take)
        display(Audio(f"{out}/{number}_ai_{take}.wav"))

def real(n): return f"{n}_real.wav"
def ai(n, take): return f"{n}_ai_{take}.wav"
rounds = {"round1_A": real(ROUND1[0]), "round1_B": ai(*ROUND1),          # human, AI
          "round2_A": ai(*ROUND2), "round2_B": real(ROUND2[0]),          # AI, human
          "round3_A": ai(*ROUND3[:2]), "round3_B": ai(ROUND3[0], ROUND3[2])}   # AI, AI
print("\nREEL FILES")
for name, source in rounds.items():
    run("cp", f"{out}/{source}", f"{out}/{name}.wav")
    print(name, "<-", source)
    display(Audio(f"{out}/{name}.wav"))
run("tar", "-czf", "/kaggle/working/reel.tar.gz", "-C", out, *[f"{n}.wav" for n in rounds])
print("download /kaggle/working/reel.tar.gz")
