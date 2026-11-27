"""Minimal Flask web UI: submit a repo, watch progress, preview and download the results."""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from ..ingest import _is_remote, GITHUB_SHORTHAND
from ..pipeline import ALL_OUTPUTS, Options, run

STAGES = [("fetch", "Resolving source"), ("analyze", "Analyzing"), ("understand", "Understanding"),
          ("images", "Rendering diagrams"), ("docs", "Writing documentation"), ("slides", "Building slide deck"),
          ("video", "Producing demo video"), ("done", "Done")]

RES = {"360p": (640, 360), "480p": (854, 480), "720p": (1280, 720), "1080p": (1920, 1080)}


class JobStore:
    def __init__(self, root: Path, workers: int = 1):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        self.pool = ThreadPoolExecutor(max_workers=workers)
        for meta in sorted(root.glob("*/job.json")):
            try:
                job = json.loads(meta.read_text(encoding="utf-8"))
                if job.get("status") in {"queued", "running"}:
                    job["status"] = "interrupted"
                self.jobs[job["id"]] = job
            except (OSError, json.JSONDecodeError, KeyError):
                continue

    def _save(self, job: dict) -> None:
        d = self.root / job["id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "job.json").write_text(json.dumps(job, indent=2, default=str), encoding="utf-8")

    def submit(self, source: str, opts: Options) -> dict:
        jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        job = {"id": jid, "source": source, "status": "queued", "log": [], "created": time.time(),
               "report": None, "options": {k: v for k, v in asdict(opts).items() if k not in {"cache_dir", "api_key"}}}
        with self.lock:
            self.jobs[jid] = job
            self._save(job)
        self.pool.submit(self._run, jid, source, opts)
        return job

    def _run(self, jid: str, source: str, opts: Options) -> None:
        job = self.jobs[jid]

        def progress(msg: str):
            with self.lock:
                job["log"].append(f"{time.strftime('%H:%M:%S')}  {msg}")
                for key, prefix in STAGES:
                    if msg.startswith(prefix):
                        job["stage"] = key
                m = __import__("re").search(r"rendered (\d+)/(\d+) frames", msg)
                if m:
                    job["video_progress"] = int(m.group(1)) / max(1, int(m.group(2)))
                self._save(job)

        job["status"] = "running"
        try:
            report = run(source, self.root / jid / "output", opts, progress)
            job["report"] = asdict(report)
            job["status"] = "done" if report.ok else "partial"
        except Exception as e:  # noqa: BLE001
            job["status"] = "failed"
            progress(f"[fatal] {e}")
        job["finished"] = time.time()
        with self.lock:
            self._save(job)

    def get(self, jid: str) -> dict | None:
        return self.jobs.get(jid)

    def list(self) -> list[dict]:
        return sorted(({k: v for k, v in j.items() if k != "log"} for j in self.jobs.values()),
                      key=lambda j: -j["created"])


def create_app(workdir: Path, remote_only: bool | None = None) -> Flask:
    app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))
    store = JobStore(Path(workdir).resolve() / "jobs", workers=int(os.environ.get("REPO2DEMO_WORKERS", "1")))
    if remote_only is None:
        remote_only = os.environ.get("REPO2DEMO_REMOTE_ONLY", "0") == "1"
    app.config["store"] = store

    @app.get("/")
    def index():
        return render_template("index.html", remote_only=remote_only)

    @app.get("/api/jobs")
    def list_jobs():
        return jsonify(store.list())

    @app.post("/api/jobs")
    def create_job():
        data = request.get_json(silent=True) or request.form.to_dict()
        source = (data.get("source") or "").strip()
        if not source:
            return jsonify(error="source is required"), 400
        if remote_only and not (_is_remote(source) or GITHUB_SHORTHAND.match(source)):
            return jsonify(error="this server only accepts git URLs"), 400
        outputs = data.get("outputs") or list(ALL_OUTPUTS)
        if isinstance(outputs, str):
            outputs = [o.strip() for o in outputs.split(",")]
        w, h = RES.get(data.get("resolution", "720p"), RES["720p"])
        try:
            duration = max(15.0, min(180.0, float(data.get("duration", 60))))
        except (TypeError, ValueError):
            duration = 60.0
        opts = Options(outputs=tuple(o for o in ALL_OUTPUTS if o in outputs),
                       provider=data.get("provider", "auto"), model=data.get("model") or None,
                       duration=duration, width=w, height=h, tts=data.get("tts", "auto"),
                       ref=(data.get("ref") or None), music=str(data.get("music", "true")).lower() != "false",
                       captions=str(data.get("captions", "true")).lower() != "false",
                       api_key=(data.get("api_key") or "").strip() or None)
        job = store.submit(source, opts)
        return jsonify(id=job["id"], status=job["status"]), 202

    @app.get("/api/jobs/<jid>")
    def get_job(jid: str):
        job = store.get(jid)
        if not job:
            abort(404)
        return jsonify(job)

    @app.get("/jobs/<jid>/<path:path>")
    def job_file(jid: str, path: str):
        if not re.fullmatch(r"[\w-]+", jid) or not store.get(jid):
            abort(404)
        return send_from_directory(store.root / jid / "output", path)

    @app.get("/jobs/<jid>.zip")
    def job_zip(jid: str):
        if not re.fullmatch(r"[\w-]+", jid) or not store.get(jid):
            abort(404)
        return send_from_directory(store.root / jid, "output.zip", as_attachment=True,
                                   download_name=f"repo2demo-{jid}.zip")

    @app.get("/api/capabilities")
    def capabilities():
        import shutil as _sh

        from ..generators import tts
        from ..llm import _ollama_up
        return jsonify(
            ffmpeg=bool(_sh.which("ffmpeg")), git=bool(_sh.which("git")), pandoc=bool(_sh.which("pandoc")),
            tts=list(tts.available_engines()), claude=bool(os.environ.get("ANTHROPIC_API_KEY")), ollama=_ollama_up(),
            remote_only=remote_only)

    @app.get("/healthz")
    def health():
        return {"ok": True}

    return app
