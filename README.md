# repo2demo

A local web app: paste a GitHub link or a folder path, and it produces:

- **Slides** explaining what the repo is and how it's built: PowerPoint (`.pptx`, speaker notes, native charts), a self-contained HTML deck that works offline, and Marp markdown.
- **An implementation walkthrough**: it follows the real code path from an entry point through what it calls, showing each step's source with highlighted lines and a plain-English explanation.
- **Illustrated documentation**: an HTML site, Markdown and Word files, with generated images (architecture map, execution flow, code cards, module dependency graph, stats).
- **A narrated video of about one minute**: animated architecture, a flow animation, source code typed live with line-by-line highlights, spoken English narration, captions, an `.srt` file and a poster image.

## Run it locally

```bash
./run.sh                                             # macOS / Linux
powershell -ExecutionPolicy Bypass -File .\run.ps1  # Windows
docker compose up --build                            # anywhere, includes ffmpeg + voices
```

Then open http://127.0.0.1:8765. The scripts create a virtualenv, install everything (including the Piper neural voice when your platform supports it) and open the browser. The video needs `ffmpeg` (`brew install ffmpeg`, `sudo apt install ffmpeg` or `winget install Gyan.FFmpeg`).

**For good English explanations, give it a Claude API key.** Set `ANTHROPIC_API_KEY` before starting, or paste a key into *Video & AI settings* for a single job (it is never saved to disk). Without a key it falls back to offline heuristics built from docstrings, comments and the call graph. Those are accurate, but they read like generated text.

**Voice:** Piper (natural, open source, downloads a ~60 MB voice once) → macOS voices → Windows voices → eSpeak NG → Flite.

The video is built entirely with open-source tools. Pillow draws the frames, ffmpeg encodes them, Piper, eSpeak NG or Flite provide the voice, and the ambient music is generated in numpy, so there are no licensing issues.

## Features

- **Reads the whole codebase**: AST parsing for Python, declaration extraction for 20+ other languages, dependency manifests for npm, pip, Poetry, Go, Cargo, Maven, Gradle, Bundler, Composer and pub, an internal import graph, and a ranking of which files matter.
- **Three ways to write the content**: Claude (best results), a local open-source model through Ollama, or a heuristic mode that needs no network and builds everything from the README, docstrings, comments and the import graph.
- **Map/reduce understanding**: the LLM reads the most important files in batches, summarizes each one, then writes the overview, architecture, data flow, features, getting-started steps and the narration script. Hallucinated file paths are dropped before anything is rendered.
- **A one-minute demo video**: eight animated scenes (intro, why it exists, by the numbers, architecture, features, a code walkthrough typed live, quick start, outro). The narration is synthesized for each scene and the timing adjusts to fit the target length.
- **CLI and web UI**: `repo2demo generate …` or `repo2demo serve`: stage progress, tabs for the video, slides, walkthrough, docs and images, history, and deep links (`#<job>/<tab>`).
- **Fails partially, not totally**: if one output fails (for example, ffmpeg is missing), the others are still produced and the error is listed in `report.json`.

## Quick start

```bash
pip install -e .                 # Python 3.11+
sudo apt install ffmpeg          # or: brew install ffmpeg  (needed for the video)

repo2demo doctor                 # shows which optional tools were found
repo2demo generate https://github.com/expressjs/express
repo2demo generate ./my-project -o out/my-project
open repo2demo-output/express/index.html
```

To have Claude write the content:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
repo2demo generate pallets/flask              # owner/repo shorthand works
```

To use a local open-source LLM instead:

```bash
ollama pull qwen2.5-coder:7b
repo2demo generate ./my-project --provider ollama
```

### Web UI

```bash
repo2demo serve                  # http://127.0.0.1:8765
```

### Docker

```bash
docker build -t repo2demo .
docker run -p 8765:8765 -v $PWD/data:/data -v $PWD:/workspace repo2demo            # web UI
docker run --rm -v $PWD:/workspace -v $PWD/out:/out repo2demo \
  repo2demo generate /workspace -o /out/demo                                       # CLI
```

The image includes ffmpeg, eSpeak NG, git and pandoc. If you expose the web UI on a network, set `REPO2DEMO_REMOTE_ONLY=1` so it only accepts git URLs and can't read local paths.

## CLI reference

```
repo2demo generate SOURCE [-o DIR] [--ref BRANCH] [--only docs slides video] [--skip ...]
                   [--provider auto|anthropic|ollama|none] [--model NAME] [--max-files 60]
                   [--duration 60] [--resolution 720p|1080p|WxH] [--fps 24]
                   [--tts auto|piper|espeak|flite|say|none] [--voice NAME]
                   [--no-music] [--no-captions] [--no-zip] [--refresh]
repo2demo analyze SOURCE [--json [--full]]
repo2demo serve [--host 127.0.0.1] [--port 8765] [--workdir repo2demo-output]
repo2demo doctor
```

`SOURCE` can be a local directory, a git URL (https or ssh), `owner/repo`, or a GitHub `…/tree/<branch>/<subdir>` URL. Private repos work if `GITHUB_TOKEN` is set.

| Environment variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Enables Claude (picked automatically when set) |
| `REPO2DEMO_MODEL` | Claude model (default `claude-sonnet-5-5`) |
| `OLLAMA_HOST`, `REPO2DEMO_OLLAMA_MODEL` | Local LLM endpoint and model |
| `PIPER_MODEL` / `REPO2DEMO_PIPER_VOICE` | A Piper `.onnx` voice file, or a voice name to download (default `en_US-lessac-medium`) |
| `GITHUB_TOKEN` | Clone private repositories |
| `REPO2DEMO_CACHE` | Cache directory for clones and LLM responses (default `~/.cache/repo2demo`) |

## Output layout

```
repo2demo-output/<name>/
├── index.html            # landing page: video player + links to everything
├── analysis.json         # static analysis (files, symbols, deps, import graph)
├── narrative.json        # the generated story every output is rendered from
├── report.json           # outputs, timings, warnings, errors
├── images/ architecture.png flow.png tour-1..3.png dependency-graph.png hero.png …
├── docs/   site/*.html (incl. walkthrough.html)  markdown/*.md  DOCUMENTATION.md  documentation.docx
├── slides/ slides.pptx  slides.html (offline)  slides.marp.md
└── video/  demo.mp4  demo.srt  poster.png  timeline.json
```

## How it works

1. **Ingest**: copy a local path as is, or shallow-clone a git URL into the cache.
2. **Analyze**: walk the tree while respecting `.gitignore` and skipping vendored, built and binary files. Extract symbols, imports and manifests, resolve imports to files to build the module graph, and score each file by size, how often it's imported, whether it's an entry point and whether it has docs.
3. **Understand**: the heuristic narrative is always built. With an LLM, the top `--max-files` files are summarized in parallel batches, then a synthesis call returns structured JSON. That JSON replaces the heuristic content field by field, only where it's valid.
4. **Generate**: the docs, slides and video are all rendered from the same `Narrative` object, so they stay consistent with each other.
5. **Video**: TTS for each scene → scene durations fitted to the target length → frames streamed to `ffmpeg` through stdin → narration and a ducked music bed mixed in numpy → muxed MP4.

The voice quality depends on which engine is installed. Flite and eSpeak sound robotic. For natural narration, install [Piper](https://github.com/rhasspy/piper) and set `PIPER_MODEL`.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

## License

MIT
