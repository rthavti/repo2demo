FROM python:3.12-slim

# ffmpeg: video encoding + flite TTS filter, espeak-ng: TTS, git: cloning, pandoc: .docx docs
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg espeak-ng git pandoc fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY repo2demo ./repo2demo
RUN pip install --no-cache-dir . \
 && (pip install --no-cache-dir "piper-tts>=1.2" || echo "piper unavailable, using espeak")

ENV REPO2DEMO_CACHE=/data/cache
VOLUME ["/data", "/workspace"]
EXPOSE 8765

# Web UI by default; run `docker run ... repo2demo generate <src>` for the CLI.
CMD ["repo2demo", "serve", "--host", "0.0.0.0", "--port", "8765", "--workdir", "/data"]
