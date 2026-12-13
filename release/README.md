---
license: cc-by-4.0
language:
- ne
pipeline_tag: text-to-speech
datasets:
- ai4bharat/Rasa
tags:
- nepali
- tts
- flow-matching
- vocos
---

# Swar S 1: Nepali text-to-speech

Swar S 1 is the first released Swar model: an experimental Nepali voice, with the model code written from scratch in PyTorch and trained from
zero (no pretrained weights). One female voice, seven speaking styles.

Code: https://github.com/kritrim-lab/Swar-S1

```
Nepali text -> encoder -> alignment / durations -> flow decoder -> mel spectrogram -> vocoder -> audio
```

| File | Size | What | Trained steps |
|---|---|---|---|
| `swar_acoustic.pt` | 68 MB | acoustic model, 16.9M parameters (averaged weights) | 295,000 |
| `swar_vocoder.pt` | 54 MB | vocoder generator, 13.5M parameters | 220,000 |

Speaking-only files: optimizer state and discriminators are left out, so they cannot resume training.

## Use

```
git clone https://github.com/kritrim-lab/Swar-S1 && cd Swar-S1
pip install -r requirements.txt
hf download Kritrim-lab/swar-s1 --local-dir weights
python synth.py --ckpt weights/swar_acoustic.pt --vocoder weights/swar_vocoder.pt \
    --text "नमस्ते, म स्वर हुँ।" --out hello.wav
```

Runs on a CPU. Audio is 22,050 Hz mono. `python say.py --ckpt ... --vocoder ...` speaks typed lines
aloud (Linux with PipeWire).

### Styles

Put a tag before the words; it lasts until the next tag or the end of the text. No tag means neutral.

```
[sad] म आज आउन सक्दिनँ। [happy] तर भोलि पक्का आउँछु।
```

Tags: `[angry]` `[disgusted]` `[fearful]` `[happy]` `[sad]` `[surprised]`. The styles are mild: mostly
changes in loudness and pace.

### Options

`--speed` (above 1 is faster), `--steps` (decoder steps, default 32; fewer is faster, rougher),
`--temperature` (variation, default 1.0; lower sounds flatter and more robotic).

## Input text

Devanagari only. Digits are read as Nepali words. Abbreviations, decimals and symbols are not
expanded, and characters outside Devanagari and basic punctuation are refused.

## Known limits

- Words rarely or never seen in training (English loanwords such as "CLI") can be mispronounced.
  Respelling them in Devanagari as they sound usually helps.
- Questions rise in pitch less than the real speaker's.
- Occasional loud or robotic-sounding moments.
- Emotions are subtle and have no strength control.

## Training data

[AI4Bharat Rasa](https://huggingface.co/datasets/ai4bharat/Rasa), Nepali, female speaker: about 28.7 h
(21.2 h neutral, 7.5 h in six emotions), CC BY 4.0. No training audio or text is included here.

## Responsible use

This is synthetic speech modelled on a real person's recordings. Do not use it to impersonate anyone,
to deceive listeners about who is speaking, or to create content attributed to the original speaker.
Tell listeners when audio is synthetic.

## Licence and credit

Weights: CC BY 4.0. Code: MIT (see the GitHub repository).
Credit: Swar S 1 by kritrim-lab, trained on AI4Bharat Rasa (CC BY 4.0).
