import json
import shutil
import subprocess
import time

import pytest
from pptx import Presentation

from repo2demo.analyzer import analyze
from repo2demo.content import heuristic_narrative
from repo2demo.generators.docs import build_docs
from repo2demo.generators.slides import build_slides
from repo2demo.generators.tts import ambient_music, speakable
from repo2demo.pipeline import Options, run

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def test_docs(sample_repo, tmp_path):
    p = analyze(sample_repo)
    n = heuristic_narrative(p)
    out = build_docs(p, n, tmp_path / "docs")
    for page in ("index", "architecture", "api-reference", "getting-started", "dependencies", "project-stats"):
        assert (tmp_path / "docs" / "markdown" / f"{page}.md").exists()
        assert (tmp_path / "docs" / "site" / f"{page}.html").exists()
    api = (tmp_path / "docs" / "markdown" / "api-reference.md").read_text()
    assert "TaskStore" in api and "Insert a new task" in api
    arch_html = (tmp_path / "docs" / "site" / "architecture.html").read_text()
    assert '<div class="mermaid">' in arch_html and "flowchart LR" in arch_html
    assert out["site"] == "docs/site/index.html"


def test_slides(sample_repo, tmp_path):
    p = analyze(sample_repo)
    n = heuristic_narrative(p)
    build_slides(p, n, tmp_path / "slides")
    prs = Presentation(str(tmp_path / "slides" / "slides.pptx"))
    assert len(prs.slides) >= 8
    assert prs.slides[0].notes_slide.notes_text_frame.text
    html = (tmp_path / "slides" / "slides.html").read_text()
    assert "<section class=\"slide" in html and n.name in html and "cdn." not in html
    assert (tmp_path / "slides" / "slides.marp.md").read_text().startswith("---\nmarp: true")


def test_speakable():
    assert speakable("Run `npm install` -> restartBus in watch.js") == "Run N P M install then restart Bus in watch dot js"


def test_music_is_bounded():
    m = ambient_music(5)
    assert len(m) == 5 * 22050 and float(abs(m).max()) <= 1.0


@needs_ffmpeg
def test_full_pipeline_with_video(sample_repo, tmp_path):
    opts = Options(duration=20, width=320, height=180, fps=8, tts="none", provider="none",
                   cache_dir=tmp_path / "cache")
    report = run(str(sample_repo), tmp_path / "out", opts)
    assert report.ok, report.errors
    mp4 = tmp_path / "out" / "video" / "demo.mp4"
    assert mp4.exists() and (tmp_path / "out" / "video" / "poster.png").exists()
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4)],
                               capture_output=True, text=True).stdout)
    assert 19 <= dur <= 75
    assert (tmp_path / "out" / "index.html").exists()
    assert (tmp_path / "out.zip").exists()
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    assert set(rep["outputs"]) >= {"docs", "slides", "video"}


def test_web_api(sample_repo, tmp_path):
    from repo2demo.web.app import create_app

    app = create_app(tmp_path / "web")
    c = app.test_client()
    assert c.get("/").status_code == 200
    assert c.post("/api/jobs", json={}).status_code == 400
    r = c.post("/api/jobs", json={"source": str(sample_repo), "outputs": ["docs"], "provider": "none"})
    assert r.status_code == 202
    jid = r.get_json()["id"]
    for _ in range(100):
        job = c.get(f"/api/jobs/{jid}").get_json()
        if job["status"] not in {"queued", "running"}:
            break
        time.sleep(0.1)
    assert job["status"] == "done", job
    assert c.get(f"/jobs/{jid}/docs/site/index.html").status_code == 200
    assert c.get(f"/jobs/{jid}/../../etc/passwd").status_code == 404
    assert c.get(f"/jobs/{jid}.zip").status_code == 200

    remote_app = create_app(tmp_path / "web2", remote_only=True)
    assert remote_app.test_client().post("/api/jobs", json={"source": str(sample_repo)}).status_code == 400


def test_images_and_walkthrough(sample_repo, tmp_path):
    from repo2demo.generators.images import build_images
    p = analyze(sample_repo)
    n = heuristic_narrative(p)
    imgs = build_images(p, n, tmp_path / "img", width=800, height=450)
    assert {"architecture", "tour-1", "dependency-graph"} <= set(imgs)
    build_docs(p, n, tmp_path / "docs", tmp_path / "img", imgs)
    walk = (tmp_path / "docs" / "markdown" / "walkthrough.md").read_text()
    assert "images/tour-1.png" in walk and "Step 1" in walk
    assert (tmp_path / "docs" / "site" / "images" / "tour-1.png").exists()
