<p align="center">
  <img src=".github/banner.jpg" alt="PAN 2 for Forge Neo banner"/>
</p>

# 🌍 PAN 2 for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![reForge](https://img.shields.io/badge/reForge-Gradio_6-blue)](https://github.com/Panchovix/stable-diffusion-webui-reForge)
[![Gradio](https://img.shields.io/badge/Gradio-4.40_%7C_6-orange)](https://gradio.app/)
[![Version](https://img.shields.io/badge/Version-0.3.1-brightgreen)](https://github.com/eduardoabreu81/pan2-forge-neo)
![Status](https://img.shields.io/badge/Status-Work_in_progress-orange)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) and [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)**

</div>

Generate **videos of up to 20 seconds** with **[PAN 2](https://huggingface.co/IFM/PAN2)**, the world model by the Institute of Foundation Models (MBZUAI), inside Forge Neo - describe a scene and what happens in it, or start from a picture, and get an MP4 made with the checkpoint, preset and Generate button you already know. **[FastPAN2](https://huggingface.co/IFM/FastPAN2)**, its 8-step version, works too.

> [!Important]
> **Work in progress.** Text-to-video and image-to-video work; for what does not, see [Not supported](#-not-supported). PAN 2 is a **29-billion-parameter** model: plan for a large graphics card and plenty of system RAM.
>
> This extension requires an up-to-date **Forge Neo** (the `neo` branch, version 2.32 or later) or **reForge**. On an older version it stays disabled and tells you so in the console - the WebUI itself keeps working as usual. On reForge it adds what reForge's own PAN 2 lacks: see [reForge](#-reforge).

---

## 📋 Table of Contents

- [What's New](#-whats-new)
- [Features](#-features)
- [reForge](#-reforge)
- [Not supported](#-not-supported)
- [Installation](#-installation)
- [Recommended Settings](#%EF%B8%8F-recommended-settings)
- [Tips](#-tips)
- [Credits](#-credits)

---

## 🆕 What's New

### v0.3.1 - Off reForge's Verified List

- **Off reForge's list of verified scripts** - the extension no longer adds itself to it, so reForge decides which scripts it has verified. reForge's notice about scripts not verified with a model family may name this extension again

### v0.3.0 - FastPAN2 And reForge

- **FastPAN2** - IFM's distilled PAN 2 makes a clip in **8 steps without CFG**, about 12 times fewer model passes than PAN 2. Pick its checkpoint and the **FastPAN 2** UI preset; it takes the same text encoder, VAE, prompts and first frame
- **Works on reForge** - on [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge) (Gradio 6), which runs both models itself in its **Video** tab, the extension adds what reForge lacks: a clip that starts from your picture (the **First frame** field), the released negative prompt when yours is empty, descriptions kept as you wrote them, and the released settings under **Family defaults**
- **Comfy-Org's PAN 2 files** - `pan2_int8_convrot` from [Comfy-Org/PAN2](https://huggingface.co/Comfy-Org/PAN2) now loads; before, it stopped with an error. The files the README linked until now are no longer on Hugging Face, so the links are Comfy-Org's

Full version history: [Changelog](https://github.com/eduardoabreu81/pan2-forge-neo/wiki/Changelog) on the wiki.

---

## 🎯 Features

### 🎬 Video from Text or from a Picture

- **txt2img** - describe the scene and what happens, and PAN 2 makes the clip
- **img2img** - your input image becomes the first frame, and PAN 2 continues from it
- Clips at **24 FPS**, up to **20 seconds**, saved as an MP4 in Forge's usual result area
- **Frames** takes the place of Batch Size: 241 frames are 10 seconds
- On Forge Neo, each clip comes with a `.json` file with its prompt, seed and settings. Turn it off in **Settings > PAN 2**

### ⚡ FastPAN2

- **[FastPAN2](https://huggingface.co/IFM/FastPAN2)**, IFM's distilled PAN 2, makes a clip in **8 steps without CFG** - about 12 times fewer model passes than PAN 2's 50 steps at CFG 2.5
- Recognized on its own when you pick its checkpoint; the **FastPAN 2** UI preset sets its recipe
- Same text encoder, VAE, prompts and image-to-video as PAN 2

### 🧭 Made for PAN 2's Prompts

- PAN 2 was trained on **structured descriptions** of a scene: style, lighting, the people and objects in it, and what happens second by second. The prompt box takes them exactly as written
- An **empty negative prompt** becomes the one PAN 2 was released with, timed to the length of your clip
- The **token counter** shows how much of PAN 2's limit of 1536 tokens your prompt uses

### 🎛️ Familiar Forge Controls

- Runs inside txt2img and img2img - no separate tab, no extra program
- Works with the Forge Neo model folders and the **VAE / Text Encoder** selector you already use
- The **PAN 2** UI preset (**pan2** on an older Forge Neo) sets the official recipe: Euler, Simple, 50 steps, CFG 2.5, Shift 9
- Community files in **INT8 ConvRot** and **NVFP4** load as they are

### 🛡️ Safe by Design

- Changes no Forge Neo file - remove the extension and everything is as it was
- Checks your Forge Neo at startup and stays disabled if something it needs is missing
- Checks the VAE you select, and explains clearly when it does not fit PAN 2
- Other models are not affected

---

## 🔁 reForge

The extension also runs on **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** (Panchovix, Gradio 6), which loads PAN 2 and FastPAN2 itself on ComfyUI's code, in its **Video** tab. There the extension adds only what reForge lacks, without changing any reForge file:

- **Start from a picture** - choose the **Image** mode and put it in the **First frame** field; the clip continues from it
- **The released negative prompt** - an empty one becomes the one PAN 2 was released with, timed to your clip. FastPAN2 needs none
- **Descriptions as you wrote them** - reForge cuts prompts at `#` and `//`, and Dynamic Prompts reads the braces and the `|` as its own syntax; the extension gives the model the whole description
- **The released settings** - the **Family defaults** button sets 50 steps at CFG 2.5 for PAN 2 and 8 steps at CFG 1 for FastPAN2, and clips are 24 FPS. Pick **Euler** and **Simple** yourself
- **The limit of 1536 tokens** - a notice when a description goes past it. reForge hides the token counter in its Video tab; the one in **txt2media** counts out of 1536 with PAN 2 loaded

<p align="center"><img src=".github/images/reforge-first-frame.jpg" alt="Two rows: a picture of a BMX rider at the foot of a dirt jump, then three frames of the clip made from it on reForge. Without the extension the clip shows another rider in another place; with it, the rider of the picture takes the jump" width="900"></p>
<p align="center"><sub>FastPAN2 on reForge, 8 steps, 5 seconds at 832×480. Left: the picture given as the first frame. Top: without the extension. Bottom: with it</sub></p>

Use the same files as on Forge Neo. The UI presets are Forge Neo's.

---

## 🚧 Not supported

- **Prompt rewriter** - the official workflow turns a short idea into PAN 2's structured description with a language model. Write the description yourself or with any chat assistant (see [Tips](#-tips))
- **The official release in parts** - IFM's own files are split into many pieces; use the single files listed below
- **GGUF** files
- **The PAN 2 guardrail** - IFM recommends running PAN 2 behind its separate [safety filter](https://github.com/ifm-ai/pan2-guardrail), which is not part of this extension
- **Sparse attention for FastPAN2** - FastPAN2 was trained with sparse attention (VSA), which makes it faster still on the newest cards; here it runs with full attention, as ComfyUI does by default
- **Clips longer than 15 seconds from the slider** - the Frames slider stops at 361 frames; the model goes up to 481 frames through the API

---

## 📦 Installation

1. Open Forge Neo or reForge
2. Go to **Extensions** → **Install from URL**
3. Paste: `https://github.com/eduardoabreu81/pan2-forge-neo`
4. Click **Install** and restart the WebUI
5. Place the files in the usual folders:

| Part | File | Size | Folder |
| :--- | :--- | ---: | :--- |
| PAN 2 model | [pan2_int8_convrot](https://huggingface.co/Comfy-Org/PAN2/blob/main/diffusion_models/pan2_int8_convrot.safetensors) | 26.7 GB | `models/Stable-diffusion` |
| FastPAN2 model | [fastpan2_int8_convrot](https://huggingface.co/Comfy-Org/PAN2/blob/main/diffusion_models/fastpan2_int8_convrot.safetensors) | 27.5 GB | `models/Stable-diffusion` |
| Text encoder | [qwen3.5_9b_int8_convrot](https://huggingface.co/Comfy-Org/PAN2/blob/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors) | 9.7 GB | `models/text_encoder` |
| VAE | [wan2.2_vae](https://huggingface.co/Comfy-Org/PAN2/blob/main/vae/wan2.2_vae.safetensors) | 1.4 GB | `models/VAE` |

Get PAN 2, FastPAN2 or both: they share the text encoder and the VAE. The VAE is the Wan 2.2 one (48 channels) - the Wan 2.1 VAE does not work with PAN 2.

6. Make sure **FFmpeg** is installed, as for any video model in Forge Neo
7. Pick the **PAN 2** UI preset (**FastPAN 2** for FastPAN2) and the model, and under **VAE / Text Encoder** select the text encoder and the VAE. On reForge, open the **Video** tab and pick the model, the **SD VAE** and the **Text Encoder** at the top of the page

---

## ⚙️ Recommended Settings

| Model | Sampler | Schedule type | Steps | CFG | Shift |
| :--- | :--- | :--- | :--- | :--- | :--- |
| PAN 2 | Euler | Simple | 50 | 2.5 | 9 |
| FastPAN2 | Euler | Simple | 8 | 1 | - |

The **PAN 2** and **FastPAN 2** presets set these. FastPAN2 samples on its own fixed schedule, so the Shift slider does nothing for it, and it uses no negative prompt.

**Width and Height** must be multiples of 32. PAN 2 was trained at **1248×704** (landscape); **704×1248** works for portrait. Forge's Width and Height sliders move in steps of 64, so in the UI 1248 becomes **1280**, which works too; for 1248 exactly, set `"txt2img/Width/step": 32` and `"txt2img/Height/step": 32` (and the same for img2img) in `ui-config.json` with Forge closed.

**Frames** sets the length and follows the pattern 4 × n + 1. The slider moves one second at a time:

| Frames | Length at 24 FPS |
| :--- | :--- |
| 121 | 5 seconds |
| 241 | 10 seconds (the default) |
| 361 | 15 seconds |

**img2img** - set **Denoising strength** to 1 (the clip starts from noise, with your picture as its first frame) and **Resize mode** to **Crop and resize**, which is how PAN 2 was trained.

---

## 💡 Tips

- **Write structured descriptions.** PAN 2 was trained on descriptions of the scene in JSON, and follows them much better than a plain sentence - see the example below
- **Dynamic Prompts can stay on** - it would read the braces and the `|` of the JSON as its own syntax, so the extension gives PAN 2 the description exactly as you wrote it
- **Leave the negative prompt empty** to use the one PAN 2 was released with (FastPAN2 needs none)
- Keep the description **under about 1480 tokens**: the token counter shows the count once PAN 2 is loaded (before the first generation it still shows the previous model's limit), and PAN 2 ignores what goes beyond 1536
- **[Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo)** writes the description for you: with the **pan2** preset its panel becomes a timeline of the clip, with the events, camera moves and each subject's actions
- Set the times in the description to the length of your clip - 241 frames are 0 to 10 seconds
- From a picture, describe the picture in **init_frame_visual_description** and what happens next in **events**
- Start with a short clip at a small size to check your setup, then go longer
- PAN 2 is released under the [Apache 2.0 license](https://huggingface.co/IFM/PAN2). Read its intended uses and limits on the model page, and say that a video is AI-generated wherever it could be mistaken for real footage

<details>
<summary><b>✍️ How a PAN 2 description is written</b></summary>

A short example of 5 seconds:

```json
{"video_style":"realistic handheld footage, one continuous shot","lighting":"soft overcast daylight","perspective_view":"eye-level medium shot","subjects_lifecycle":[{"subject_id":"<|Subject1|>","display_name":"potter","subject_attribute":"a woman in a clay-stained apron"}],"init_frame_visual_description":"A potter sits at a spinning wheel with a wet lump of clay, shelves of bowls behind her.","events":[{"event_index":0,"time_range_sec":"0 to 5","event_description":"She presses her thumbs into the clay and draws it up into a tall cylinder.","camera_motion":[{"time_range_sec":"0 to 5","camera_motion":["static"]}],"contained_actions":[{"time_range_sec":"0 to 5","action":"<|Subject1|> shapes the clay into a cylinder"}]}],"quality":{"video_quality":"sharp natural detail","text_logos_overlays":null,"artifacts":null}}
```

- **video_style**, **lighting** and **perspective_view** describe the look and the shot
- **subjects_lifecycle** lists the people and moving objects, each with an ID such as `<|Subject1|>`
- **init_frame_visual_description** is the first frame, as a still picture
- **events** follow each other from 0 to the end of the clip, each with its camera moves and the actions of each subject
- Camera moves use fixed words: `static`, `pan_left`, `pan_right`, `tilt_up`, `tilt_down`, `track_left`, `track_right`, `dolly_forward`, `dolly_backward`, `dolly_up`, `dolly_down`, `zoom_in`, `zoom_out`, `roll_clockwise`, `roll_counterclockwise`, `unstable`

The full rules are in PAN 2's official [prompt guide](https://github.com/ifm-ai/PAN2/blob/main/inference/pan-prompt-rewriter/system_prompt.md). Giving that guide and your idea to a chat assistant is a quick way to get a good description.

</details>

---

## 📄 Credits

- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[PAN 2](https://huggingface.co/IFM/PAN2)** by the Institute of Foundation Models (IFM), MBZUAI
- **[Diffusers](https://huggingface.co/docs/diffusers/main/en/api/pipelines/pan2)** - official implementation of the model
- **speedyrulz** - the first PAN 2 support for ComfyUI, which this extension was ported from
- **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** and **[Comfy-Org](https://huggingface.co/Comfy-Org/PAN2)** - the FastPAN2 implementation this one follows, and the model files
- **[Wan-AI](https://huggingface.co/Wan-AI)** - the Wan 2.2 VAE
- **[Qwen](https://huggingface.co/Qwen)** - the Qwen3.5 text encoder

---

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE). PAN 2 and its parts have their own licenses.

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[Report Bug](https://github.com/eduardoabreu81/pan2-forge-neo/issues)** • **[Request Feature](https://github.com/eduardoabreu81/pan2-forge-neo/issues)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
