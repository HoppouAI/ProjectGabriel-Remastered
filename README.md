<p align="center">
  <picture>
    <img alt="Project Gabriel" src="https://hoppou.ai/images/projects/ProjectCardHoppouAI-GabrielRemaster.webp" width="600">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/HoppouAI/ProjectGabriel-Remastered/releases"><img alt="GitHub Release" src="https://img.shields.io/github/v/release/HoppouAI/ProjectGabriel-Remastered?style=flat-square&color=6366f1"></a>
  <a href="https://github.com/HoppouAI/ProjectGabriel-Remastered/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/license-AGPL--3.0-6366f1?style=flat-square"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python" src="https://img.shields.io/badge/python-3.11_|_3.12-6366f1?style=flat-square&logo=python&logoColor=white"></a>
  <a href="https://discord.gg/ZNWTYTk4Vq"><img alt="Discord" src="https://img.shields.io/badge/discord-join-6366f1?style=flat-square&logo=discord&logoColor=white"></a>
</p>

# Project Gabriel

A real-time AI companion built for VRChat. Gabriel walks around, talks to people, remembers who they are, and has his own personality. He listens through Gemini Live's native audio streaming, sees through computer vision, and controls his avatar through OSC. Built by [Hoppou AI](https://hoppou.ai).

**VRChat is completely optional.** Gabriel runs just fine without it: you can talk to him through Discord, the WebUI, or any other interface. He was designed around VRChat and that's where he shines brightest, but nothing locks you into it. The Discord bot, social server, and local backend all work standalone.

Most of the well known VRChat AI companions out there are either closed source, locked behind a paywall, or both. Gabriel breaks that pattern. He is free, open source, and designed so anyone with a Gemini API key and a Windows machine can have their own AI companion without paying a cent or signing up for someone else's service. That's the whole point.

---

## Generated full body motion

Ask him to dance, sit down, or do a backflip and a text-to-motion diffusion model generates it live, streamed onto his avatar at 20fps. No mocap, no canned animations, no SteamVR. Currently on the `motion-server` branch.

https://github.com/user-attachments/assets/ea35eeeb-7c44-4c7f-af70-9b1d3386fbef

---

## Features

<table>
  <tr>
    <td>🎙️</td>
    <td><strong>Gemini Live audio</strong><br>Real-time voice conversations powered by Gemini. Gabriel talks naturally with one of eight built-in voices, no robotic TTS middleware needed.</td>
    <td>👁️</td>
    <td><strong>Computer vision</strong><br>Sees the game world through screen capture. Finds people in the room, and can follow them around.</td>
  </tr>
  <tr>
    <td>🎮</td>
    <td><strong>Full OSC control</strong><br>Walks, turns, jumps, crouches, grabs objects, and types into the chatbox. Everything you can do with a keyboard and mouse, Gabriel does through VRChat's OSC interface.</td>
    <td>🧠</td>
    <td><strong>Persistent memory</strong><br>Remembers people, places, and conversations across sessions. Stores long term facts, short term context, and quick notes with smart semantic search.</td>
  </tr>
  <tr>
    <td>🎭</td>
    <td><strong>Switchable personalities</strong><br>Define different personas for Gabriel and let him switch between them on the fly. He can change his whole vibe mid-conversation based on context.</td>
    <td>🧭</td>
    <td><strong>Spatial navigation</strong><br>Maps out VRChat worlds and finds his way around. Saves waypoints, explores on his own, and remembers the layout of every world he visits.</td>
  </tr>
  <tr>
    <td>🌐</td>
    <td><strong>WebUI dashboard</strong><br>A clean browser dashboard with live console output, memory management, vision controls, mapping view, waypoints, and OBS overlay support.</td>
    <td>🔌</td>
    <td><strong>Plugin system</strong><br>Extend Gabriel with drop-in plugins. Add new tools, custom voices, chatbox widgets, or hook into events. Official Plugins: https://github.com/HoppouAI/ProjectGabriel-Plugins</td>
  </tr>
  <tr>
    <td>💬</td>
    <td><strong>Discord bot</strong><br>Gabriel hangs out in your Discord server too, with his own Gemini session. Reads messages, replies naturally, and keeps track of each channel separately.</td>
    <td>🔗</td>
    <td><strong>VRChat API</strong><br>Search and switch avatars, look up friends, find worlds, update your status, send friend requests, and invite people to your instance.</td>
  </tr>
  <tr>
    <td>🔑</td>
    <td><strong>API key rotation</strong><br>Add backup Gemini API keys and Gabriel cycles through them automatically when he hits a rate limit. No downtime, no manual intervention.</td>
    <td>🏠</td>
    <td><strong>Local backend</strong><br>Optionally run everything on your own machine with LM Studio, parakeet.cpp speech recognition, and any TTS provider. Nothing leaves your computer.</td>
  </tr>
  <tr>
    <td>🤸</td>
    <td><strong>Generated motion</strong><br>A text-to-motion diffusion model drives his whole body in real time. Dancing, sitting, lying down, backflips, and walking that actually moves him through the world. On the <code>motion-server</code> branch.</td>
    <td>📡</td>
    <td><strong>Raycast sensor rig</strong><br>Avatar mounted raycasts give him engine-truth distances for walls, ledges, ceilings and floors, so he navigates worlds without walking into things.</td>
  </tr>
</table>

---

## Quick Start

1. Download the **latest release** from the [Releases page](https://github.com/HoppouAI/ProjectGabriel-Remastered/releases) and extract it.
2. Open the folder and run `setup.bat`. It downloads Python 3.12, installs everything, and asks about GPU support.
3. When setup finishes, run `run.bat` to start Gabriel.

If Windows is hiding file extensions, the files will just say `setup` and `run` without the `.bat`. Same thing.

The WebUI is at **http://localhost:8766** once running.

---

## Prerequisites

- **Two virtual audio cables** for routing audio through VRChat. [VB-Audio Cable](https://vb-audio.com/Cable/) (standard) plus [VB-Audio Hi-Fi Cable](https://vb-audio.com/Cable/#DownloadASIOBridge) (secondary).
- **A Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey). Free tier works.
- **Python 3.11 or 3.12.** The setup script auto-downloads 3.12 if needed. 3.13+ is not supported.
- **VRChat** on the same machine, with OSC enabled in the action menu.

---

## Audio Routing

After starting Gabriel, set these in the Windows Volume Mixer (right-click the speaker icon):

| Application | Output | Input |
|:---|:---|:---|
| Python | CABLE Input (VB-Audio Virtual Cable) | Hi-Fi Cable Output (VB-Audio Hi-Fi) |
| VRChat | Hi-Fi Cable Input (VB-Audio Hi-Fi) | Default / Microphone |

Then in VRChat Settings &rarr; Audio &rarr; Microphone:

- **Microphone Device:** `CABLE Output` (VB-Audio Virtual Cable)
- **Noise Suppression:** OFF
- **Activation Threshold:** 0%

---

## Configuration

Settings are split into a few small files in the `config` folder. `configurator.bat` writes them for you, and you can also edit them by hand.

Your files only hold the settings you changed. Every option, with what it does and its default value, is listed in the matching file in `config/defaults`. To change something, copy the line from the defaults file into your own file, keeping the section it sits under, and change the value. Leave the files in `config/defaults` alone, updates replace them.

| File | What goes in it |
|:---|:---|
| `secrets.yml` | Your Gemini API key (required) and backup keys, VRChat login, and any other keys or passwords. Keep this one private |
| `gabriel.yml` | App name, which brain to run (`gemini_live` or `local`), logging, privacy, plugin settings |
| `gemini.yml` | Gemini Live model, voice, voice activity detection, thinking, context compression |
| `local.yml` | The local brain: your LLM server, speech recognition, local vision |
| `voice.yml` | Which TTS voice to use, and your audio devices |
| `vrchat.yml` | OSC ports, chatbox settings, VRChat API options, the social server |
| `body.yml` | Motion generation, emotions, face tracking, wandering, person tracking |
| `vision.yml` | Screen capture |
| `memory.yml` | Memory backend and the [Mind](#mind) |
| `extras.yml` | Music, music generation, OBS overlay, web search, big tool results, Discord |

A fresh `gemini.yml` that only switches models looks like this:

```yaml
gemini:
  model: "gemini-3.8-live"
```

### Upgrading to the Gemini 4 Live update

This update moves Gabriel to `gemini-4-live` and to version 3 of Google's `google-genai` library. A few things changed:

- **Update the library once.** The new version is required. Run `setup.bat` again, or run `.\bin\uv.exe pip install google-genai==3.7.0` from the Gabriel folder. Without it Gemini 4 Live features fail to start.
- **The default model is now `gemini-4-live`.** If you never set a model yourself, you are switched over automatically. If `config/gemini.yml` names a model, that one is kept. `gemini-3.8-live` and the extended thinking model still work.
- **Your thinking level decides how `gemini-4-live` behaves.** `minimal` (the default) is the fast mode. `low`, `medium` and `high` switch on deep thinking mode, where every tool runs in the background and replies take longer. Check the `level` line under `thinking` in `config/gemini.yml` if he feels slower than before. Right now deep thinking mode also skips a lot of tool calls (he says he is checking something and never does), so stay on `minimal` if you rely on tools.
- **Personality switches stick.** The active personality is now part of his prompt, so it survives reconnects. On `gemini-4-live` a switch is pushed straight into the running session.
- **Plugins that talk to Gemini directly** keep working. Gabriel tells the library to keep using Google's `v1beta` API, which is what version 2 used, so preview models and the `-latest` aliases still exist. A plugin that imports `httpx` itself needs to keep `httpx` in its own requirements, the library no longer installs it.

Upgrading from an older version with a single `config.yml`? Just start Gabriel. He splits it into the new files on startup and keeps the old one as `config.yml.bak`.

Prompt files live in `config/prompts/`. Personalities live in `config/prompts/personalities.yml`.

### Models

Any Gemini Live model works. Set `model` under the `gemini` section in `config/gemini.yml`.

| Model | Notes |
|:---|:---|
| `gemini-4-live` | Default. Fast at thinking level `minimal`, thinks harder in the background at `low`, `medium` or `high`. Has proactive video, live context updates and 2,000+ voices. |
| `gemini-3.8-live` | Previous generation. Reasons on its own, no thinking settings needed. |
| `gemini-3.8-live-extended-thinking` | Previous generation deep thinking model. Replaced by `gemini-4-live` at a higher thinking level. |
| `gemini-3.1-flash-live-preview` | Older generation. |
| `gemini-2.5-flash-native-audio-preview-*` | Legacy models. |

Older and newer models are all supported. Anything not recognized falls back to the closest generation based on the version number and says so in the console on startup.

**Thinking settings fix themselves.** The `thinking` section has a token budget for 2.5 models and a level for 3.x and 4 models. Whichever one your model does not understand gets dropped automatically, and the reason is printed on startup. Picking the wrong one cannot break a session.

### Gemini 4 Live features

These only work on `gemini-4-live`. On older models they are skipped, and the console says why.

**Proactive video.** Gabriel can speak up on his own when what he sees changes, like someone walking into view, instead of only answering when spoken to. Turn vision on in `config/vision.yml`, then open `config/gemini.yml` and set `proactive_video` to `true` under the `gemini` section.

**Realtime video.** The full setup Google intends for proactive video: a steady 1 frame per second (the most the API takes), no slowing down while nobody is talking, frames keep coming while he talks, and proactive audio and video switched on together. He notices and reacts to changes much faster, but it costs a lot more tokens. Set `realtime_video` to `true` under the `gemini` section in `config/gemini.yml`. It turns proactive video on by itself and only does anything on `gemini-4-live`. If his vision captures a screen that shows the WebUI, he can read his own chat log and start answering it, so point vision at VRChat instead.

**Live context updates.** When you switch his personality from the WebUI, or he switches it himself, the new prompt goes straight into the running session with no reconnect. The WebUI can also push a fresh prompt and tool list into the session through `POST /api/update-context`, handy after editing `config/tools.yml`. To turn it off, set `context_updates` to `false` under the `gemini` section in `config/gemini.yml`.

**More voices.** On top of the eight classic voices there are over 2,000 presets. To browse them, run:

```bash
.venv\Scripts\python.exe scripts\list_gemini_voices.py --search calm
```

Then put the name from the first column into the `voice` line under `gemini` in `config/gemini.yml`. `--gender`, `--language` and `--mine` narrow the list. Replicated voices (ids starting with `voice_` or `voicekey_`) work too if your Google project is on a tier that allows voice replication. Designed voices are not supported by the model.

### Mind

With the mind turned on, Gabriel actually learns from his sessions instead of only remembering what he chose to save mid conversation. To turn it on, open `config/memory.yml`, add a `mind:` section if it is not there yet, and set `enabled` to `true` under it. It needs the memory system on.

**He reflects after every session.** Once a session has been quiet for a while, a background model reads the transcript next to the memories it touches. It adds new memories, fixes ones that turned out wrong, promotes short term memories that came up again, and retires ones that are clearly outdated. Pinned memories are never touched.

**He learns lessons about himself.** Things like "keep answers short when a group is talking" or "Alex does not like being called buddy". Lessons get stronger every time a session confirms them and fade when nothing does. His strongest ones go into his prompt, so his behavior changes over time.

**He keeps track of people.** Each person he knows gets a short profile and a list of facts. When people he knows are in the instance, their profiles go into his prompt.

**Goals and promises carry over.** He keeps goals of his own, plans, and promises to specific people, and manages them with the `goals` tool. When someone he promised something to joins the instance he gets reminded. When nobody is talking, he gets nudged to work on a goal instead of just being told to talk to someone.

**Every change is logged and can be undone.** To see what it changed and why, run:

```bash
.venv\Scripts\python.exe -m src.mind log
```

Then undo any change by its number:

```bash
.venv\Scripts\python.exe -m src.mind undo 12
```

`lessons`, `goals` and `people <name>` show the rest. This data lives in `data/mind.sqlite`, next to your normal memories.

### Tools (`config/tools.yml`)

`config/tools.yml` controls what Gabriel can do. It is generated on first run and updated automatically as tools are added, so you never need to write it from scratch.

Each tool can be a plain on/off switch:

```yaml
tools:
  playMusic: false
```

Or the longer form, which also sets the call type:

```yaml
tools:
  playMusic:
    enabled: true
    type: non_blocking
    scheduling: silent
```

**`type`** is how the model waits for the tool:

| Value | What happens |
|:---|:---|
| `auto` | Default. Blocking on 2.5 and 3.1. On `gemini-3.8-live` and `gemini-4-live` (fast mode) each built-in tool gets a sensible pick: actions like emotes, movement and music run in the background silently, quick lookups like the time block, and slow lookups like web search run in the background and get mentioned when they finish. Plugin tools run in the background. |
| `blocking` | The model pauses and waits for the result before saying anything else. Predictable ordering, but the conversation stalls while the tool runs. |
| `non_blocking` | The tool runs in the background and the model keeps talking. Use this for anything slow. |

`gemini-3.8-live-extended-thinking`, and `gemini-4-live` at thinking level `low`, `medium` or `high`, reject blocking function calls outright, so every tool is switched to non-blocking automatically there. Those modes also ignore `scheduling`.

**`scheduling`** only applies to non-blocking tools, and decides what the model does when the result arrives:

| Value | What happens |
|:---|:---|
| `when_idle` | Default. Finishes what it is saying, then brings the result up. |
| `interrupt` | Cuts itself off to report the result straight away. |
| `silent` | Never mentions it, just knows it for later. Good for background tasks. |

As with thinking, a model that cannot honor a setting simply ignores it and the reason appears in the console. Settings on a tool you have switched off are not reported at all.

Plugins add their tools under `plugin_tools`, grouped by plugin name. Whether a plugin itself loads is controlled by its own `plugins/<name>/plugin.yml`, not by `tools.yml`.

---

## FAQ

<details>
<summary><strong>"I can't log into VRChat" / "VRChat API calls fail with 401"</strong></summary>

Delete `data/vrchat_cookies.json` and restart Gabriel. The auth cookies can get stale or corrupted, and deleting them forces a fresh login on next attempt. If it still fails, double-check the `username` and `password` fields under the `vrchat_api` section in `config/secrets.yml`.

</details>

<details>
<summary><strong>"Is VRChat required?"</strong></summary>

Not at all. Gabriel runs just fine as a standalone voice AI. You can talk to him through Discord, the WebUI at `http://localhost:8766`, or any other interface. The Discord bot, social server, and local backend all work without VRChat even installed. He was designed with VRChat in mind and that's where all the OSC, vision, and navigation features live, but nothing forces you to use it.

</details>

<details>
<summary><strong>"Does the AI have to be named Gabriel?"</strong></summary>

No. Gabriel is just the project name and the default app name. Change `app_name` in `config/gabriel.yml` and update your prompt files in `config/prompts/`. You can give him any name, personality, or backstory you want. Everything is configurable.

</details>

<details>
<summary><strong>"How do I change the AI's voice?"</strong></summary>

Set the `voice` field under `gemini` in `config/gemini.yml` to any of the eight built-in names: Puck, Charon, Kore, Fenrir, Aoede, Leda, Orus, or Zephyr. Puck and Kore are the most popular. On `gemini-4-live` you can pick from over 2,000 more, see [Gemini 4 Live features](#gemini-4-live-features). You can also use external TTS providers like Hoppou or Chirp 3 HD through the local backend.

</details>

<details>
<summary><strong>"Does the AI have to be male?"</strong></summary>

Not at all. Gabriel is fully customizable. Pick a female voice like Aoede or Zephyr, write a prompt that describes a female persona, and that's who your AI is. The project name is just a name. Everything from voice to personality to gender is defined by your config and prompt files.

</details>

<details>
<summary><strong>"Gemini Live disconnects with error 1007 or 1008"</strong></summary>

These are precondition failures, usually caused by sending audio while the model is mid-turn or sending text before the model is ready. Try switching `mode` under `gemini` &rarr; `vad` to `silero` since it gates audio during tool calls and model speech and is generally more stable on 3.1 models.

If you're on a 2.5 model, make sure `context_window_compression` is set to `enabled: true` under `gemini` to prevent the session from hitting the token limit.

</details>

<details>
<summary><strong>"I'm getting 429 rate limit errors"</strong></summary>

Add backup API keys under `gemini` &rarr; `backup_keys` in `config/secrets.yml`. Gabriel rotates keys automatically when he hits a quota limit. Each free API key has its own quota, so having a few on hand keeps things running.

</details>

<details>
<summary><strong>"The AI can't hear me" / "It never responds"</strong></summary>

Check your audio routing in the Windows Volume Mixer. Python's output should go to `CABLE Input`, and VRChat's microphone should be set to `CABLE Output`.

If routing looks right, try lowering `silence_duration_ms` under `gemini` &rarr; `vad`. 200ms is the default and works well for natural conversation.

</details>

<details>
<summary><strong>"The AI voice sounds robotic or choppy"</strong></summary>

Disable the voice effects chain by removing or commenting out the voice config in `config/voices.yml`. Pedalboard effects can sometimes introduce artifacts. If that fixes it, re-enable effects one at a time to find the culprit.

Also try switching to a different Gemini voice. Puck and Kore tend to be the most reliable.

</details>

<details>
<summary><strong>"Setup fails / packages won't install"</strong></summary>

Make sure you have Visual C++ build tools installed. If you get compiler errors during the `uv sync` step, download [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) and make sure the "Desktop development with C++" workload is selected.

If you're on an ARM machine (Snapdragon X, etc), some packages like `pyaudio` may need special handling. Hit up the Discord for help.

</details>

<details>
<summary><strong>"How do I enable the GPU for faster vision/YOLO?"</strong></summary>

Run `setup.bat` and choose option 2 (NVIDIA GPU ONLY). Setup installs the CUDA 12.8 build, tests it on your GPU, and automatically drops back to CUDA 12.6 if it doesn't work.

To swap manually instead:

```bash
# GTX 16xx / RTX 20-series and newer (including RTX 50-series)
.\bin\uv.exe pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision torchaudio --reinstall

# GTX 10-series and older
.\bin\uv.exe pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision torchaudio --reinstall
```

</details>

<details>
<summary><strong>"The chatbox shows garbled text or cuts off"</strong></summary>

VRChat's chatbox has a 144 character hard limit. Gabriel auto-paginates with `(1/N)` prefixes, but if you're seeing issues, try adjusting `chatbox_page_delay` under `vrchat` in `config/vrchat.yml` (default is 3 seconds).

</details>

<details>
<summary><strong>"Can I run this on Linux?"</strong></summary>

The project targets Windows first. Some things will work on Linux (Python code, Discord bot, social server) but OSC routing, audio device enumeration, pynput keyboard control, and the screen capture for YOLO are all Windows-specific at the moment. PRs welcome.

</details>

<details>
<summary><strong>"Where do I put my music/SFX files?"</strong></summary>

Drop them in `sfx/music/`. Gabriel can play them via the soundboard & play music tool(s).

</details>

<details>
<summary><strong>"How do I add a custom TTS voice?"</strong></summary>

Gabriel supports several TTS providers out of the box: Hoppou AI cloud, Google Chirp 3 HD, and TikTok TTS.

</details>

<details>
<summary><strong>"My config got corrupted / things are acting weird"</strong></summary>

Don't panic. Your files in the `config` folder only hold what you changed, so anything you delete from them just goes back to its default. If Gabriel says a file has a typo in it, check the indentation around the line it names against the matching file in `config/defaults`. To start over on one area, delete that file (keep `secrets.yml`) and run `configurator.bat`.

</details>

---

## Plugins

Gabriel has a drop-in plugin system. Create a folder under `plugins/<name>/` with a `plugin.yml` manifest and an `__init__.py` that subclasses `Plugin`. Plugins can:

- Register Gemini function-calling tools
- Register custom TTS providers, and custom STT / ASR providers for the local backend
- Grab vision frames the AI sees on demand (`ctx.capture_vision_frame()`)
- Write to the VRChat chatbox
- Inject text into the system prompt
- Subscribe to lifecycle events

Official plugins live at **[HoppouAI/ProjectGabriel-Plugins](https://github.com/HoppouAI/ProjectGabriel-Plugins)**. The author guide is in [plugins/README.md](plugins/README.md).

### Installing plugins

Run **`plugins.bat`** for an interactive TUI that pulls the latest plugin
list from the official repo, shows what's already installed, and one
keypress installs a plugin folder plus runs `bin\uv.exe pip install` for
any dependencies it needs. Press `L` inside the TUI to install from a
local folder or `G` to point it at a fork instead.

---

## Project Structure

```
main.py              Entry point
supervisor.py        Auto-restart on crash
configurator.py      Interactive setup wizard
plugin_installer.py  Interactive plugin installer (TUI)
src/
  audio.py           Audio I/O, effects, music/SFX
  vrchat.py          VRChat OSC client (movement, chatbox, voice)
  vrchatapi.py       VRChat REST API client (avatars, friends, worlds)
  tracker.py         YOLOv8 person tracking
  face_tracker.py    YOLOv8 face tracking
  gemini_live/       Gemini Live session management
  memory/            Persistent memory (MongoDB / SQLite + vector search)
  mind/              Reflection, lessons, people and goals across sessions
  tools/             Gemini function-calling tools
  plugins/           Plugin loader and API
discord_bot/         Discord bot (separate Gemini Live session)
social_server/       Social messaging API server (Node.js)
webui/               Dashboard HTML/JS/CSS
config/              Prompt files, voices, tool toggles
```

---

## License

Licensed under the GNU Affero General Public License v3.0. See [LICENSE](LICENSE).

Additional terms under AGPL Section 7 apply to the Gabriel AI persona. See [NOTICE.md](NOTICE.md).

---

<p align="center">
  <a href="https://discord.gg/ZNWTYTk4Vq"><img alt="Discord" src="https://img.shields.io/badge/discord-join_for_support-6366f1?style=for-the-badge&logo=discord&logoColor=white"></a>
  &nbsp;
  <a href="https://github.com/HoppouAI/ProjectGabriel-Plugins"><img alt="Plugins" src="https://img.shields.io/badge/plugins-repo-6366f1?style=for-the-badge&logo=github&logoColor=white"></a>
</p>
