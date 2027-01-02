# AI Image Detector

Press a key, and it finds the pictures on the screen (web pages, videos, games) and marks each one
with how likely it is to be AI-generated. Everything runs on the CPU of your own computer; no screenshot leaves it.

- `app/`: the Rust app. One program file plus `model.onnx`.
- `web/`: a website that checks one picture at a time with the same network, inside the browser.
- `training/`: data cleaning, teacher, distillation, post-training, tests.

Check a single picture on the [website](https://belubruh123.github.io/AI-Image-Checker/), or download the app from the
[releases page](https://github.com/belubruh123/AI-Image-Checker/releases) once the first release is out.

## Using the app

```
ai-image-detector                    wait for the hotkey, then scan the screen once
ai-image-detector --image FILE...    classify image files
ai-image-detector --screen FILE      find and classify the pictures in a screenshot file
```

**Ctrl+Shift+D** (Cmd+Shift+D on a Mac) scans the screen once, whatever program is in front. The boxes go away as
soon as something moves, or when you press the key again. In between the app takes no screenshots and does no
work. Pick other keys with `--hotkey Ctrl+Alt+F9`.

Red tag: 65% or more likely AI. Green: 35% or less. Grey: not sure.

| System | Notes |
|---|---|
| macOS | Allow *Screen Recording* when asked, then start the app again. |
| Windows | Games must run in borderless or windowed mode; exclusive full screen hides every overlay. |
| Linux | Needs X11, or Wayland with XWayland. The hotkey only works on X11. |

## Building

```
cd app && cargo build --profile dist     # Linux, Windows
cd app && bash macos/bundle.sh out       # macOS, Apple silicon and Intel in one app
```

`.github/workflows/build.yml` builds all three on GitHub: open *Actions*, *build*, *Run workflow*. A tag such as `v1.0`
also puts them on the [releases page](https://github.com/belubruh123/AI-Image-Checker/releases). Keep `model.onnx` next to
the program.

## Website

```
cd web && npm ci && npm run build     # the finished site is in web/dist
```

The network runs in the visitor's browser (WebAssembly), so there is no server part and pictures are never uploaded. Any
static host works; `.github/workflows/website.yml` publishes it on GitHub Pages. `web/detector.js` prepares pictures
exactly as the app does, so both give the same answer.

## How it works

1. **Finding pictures.** Classical image processing on the screenshot, a few milliseconds per screen.
2. **Classifying.** ViT-S/16 (21.9M parameters, started from DINOv3) on RGB plus a high-pass residual, which is where generator and
   upsampling traces are. A picture is judged from five 224 px views: three at its real size, where the fine
   texture is, and two of the whole picture made smaller, which show how everything fits together. So nothing is
   squeezed out of shape, and it works at any resolution.
3. **Watching for movement.** While boxes are shown, a few thousand points in and around the pictures are compared
   four times a second. The box of a playing video stays for five seconds.

Training is built so that the network cannot use shortcuts:

| Shortcut | What prevents it |
|---|---|
| Watermarks | The same invented marks are stamped on real and AI images; corners and borders are hidden at random |
| File format | Every image is stored the same way before training |
| Image size | The display size is drawn first and the class second, so size says nothing |
| "Anime is AI" | Every picture's style is labelled, and real and AI are drawn equally often within each style |
| AI pictures posted as real | A human-made picture is used only if it dates from before 2022 or comes from a known production |

Robustness comes from training on pairs: an untouched crop and the same image after colour, blur, frequency, noise,
opacity, rescaling, compression or a simulated phone photo of a screen. Both must get the same answer.

## Training

```
cd training
pip install -r requirements.txt
bash train_all.sh gpu      # NVIDIA GPU, 12 GB or more
bash train_all.sh cpu      # the same steps, smaller
```

Or on Kaggle's free GPUs, with more data: `python kaggle/push.py run STAGE`. `STAGES` in that file lists
them with what each one needs. The model takes this way: data0 to data5, merge, teacher, vit1, vit2; then data6,
merge2, teacher2, vit3 and data7, merge3, teacher3 with newer generators; then post, baseline and locked. `final` compares the student before and after post.

Steps: clean the data, train a DINOv3 teacher with LoRA, distil it into the small network, find the images it still
gets wrong, train on those, set the decision threshold, export, then run the locked tests once.

## Status

`app/model.onnx` is the trained network, 45 MB. The locked tests, which compare it with OpenFake's own detector on
images that were never used for training or tuning, are still running. On 2,099 development images, compressed the way
websites do it, 98.5% of the real pictures pass and 95.8% of the AI pictures are caught if their generator was in the
training data. From four newer generators that were not, 82% are caught.

## Licences

OpenFake, the main training set, is CC-BY-NC-4.0: **non-commercial use only**. A model trained on it should be treated
the same way. To sell this, retrain it on data that allows commercial use.

The network starts from Meta's DINOv3 weights, so the model is also under the [DINOv3 licence](app/DINOv3-LICENSE.md).
Pass that file on together with the model.
