"""Parse dependency manifests and detect frameworks / tooling."""
from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

# dependency name (lower-case, prefix match on "/" or exact) -> display name
FRAMEWORKS: dict[str, str] = {
    "react": "React", "next": "Next.js", "vue": "Vue", "nuxt": "Nuxt", "@angular/core": "Angular",
    "svelte": "Svelte", "@sveltejs/kit": "SvelteKit", "solid-js": "SolidJS", "astro": "Astro",
    "express": "Express", "fastify": "Fastify", "koa": "Koa", "@nestjs/core": "NestJS", "hono": "Hono",
    "electron": "Electron", "react-native": "React Native", "expo": "Expo", "vite": "Vite",
    "webpack": "webpack", "tailwindcss": "Tailwind CSS", "prisma": "Prisma", "@prisma/client": "Prisma",
    "mongoose": "Mongoose", "sequelize": "Sequelize", "typeorm": "TypeORM", "drizzle-orm": "Drizzle",
    "socket.io": "Socket.IO", "graphql": "GraphQL", "@apollo/server": "Apollo", "three": "three.js",
    "jest": "Jest", "vitest": "Vitest", "mocha": "Mocha", "playwright": "Playwright",
    "@playwright/test": "Playwright", "cypress": "Cypress", "typescript": "TypeScript",
    "django": "Django", "flask": "Flask", "fastapi": "FastAPI", "starlette": "Starlette",
    "tornado": "Tornado", "aiohttp": "aiohttp", "streamlit": "Streamlit", "gradio": "Gradio",
    "celery": "Celery", "sqlalchemy": "SQLAlchemy", "pydantic": "Pydantic", "torch": "PyTorch",
    "tensorflow": "TensorFlow", "jax": "JAX", "keras": "Keras", "scikit-learn": "scikit-learn",
    "pandas": "pandas", "numpy": "NumPy", "polars": "Polars", "transformers": "Hugging Face Transformers",
    "langchain": "LangChain", "llama-index": "LlamaIndex", "anthropic": "Anthropic SDK",
    "openai": "OpenAI SDK", "pytest": "pytest", "click": "Click", "typer": "Typer",
    "robotframework": "Robot Framework", "ansible": "Ansible", "boto3": "AWS SDK",
    "github.com/gin-gonic/gin": "Gin", "github.com/labstack/echo": "Echo", "github.com/gofiber/fiber": "Fiber",
    "github.com/spf13/cobra": "Cobra", "gorm.io/gorm": "GORM", "google.golang.org/grpc": "gRPC",
    "github.com/gorilla/mux": "Gorilla Mux",
    "actix-web": "Actix Web", "axum": "Axum", "rocket": "Rocket", "tokio": "Tokio", "serde": "Serde",
    "clap": "clap", "diesel": "Diesel", "bevy": "Bevy", "tauri": "Tauri",
    "spring-boot-starter": "Spring Boot", "spring-boot-starter-web": "Spring Boot", "junit": "JUnit",
    "hibernate-core": "Hibernate", "rails": "Rails", "sinatra": "Sinatra", "rspec": "RSpec",
    "laravel/framework": "Laravel", "symfony/symfony": "Symfony", "phpunit/phpunit": "PHPUnit",
    "flutter": "Flutter",
}


def _norm(name: str) -> str:
    return re.split(r"[\s<>=!~;\[@]", name.strip(), maxsplit=1)[0].lower()


def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def parse_manifests(root: Path) -> dict:
    """Return dict with deps, dev_deps, scripts, description, name, license, entry_points."""
    out: dict = {"deps": {}, "dev_deps": {}, "scripts": {}, "description": "", "name": "",
                 "license": "", "entry_points": []}

    def add(eco: str, names, dev: bool = False):
        bucket = out["dev_deps" if dev else "deps"].setdefault(eco, [])
        for n in names:
            n = n.strip()
            if n and n not in bucket:
                bucket.append(n)

    # --- JavaScript / TypeScript -------------------------------------------------
    pj = root / "package.json"
    if pj.is_file():
        try:
            data = json.loads(_read(pj) or "{}")
        except json.JSONDecodeError:
            data = {}
        add("npm", (data.get("dependencies") or {}).keys())
        add("npm", (data.get("devDependencies") or {}).keys(), dev=True)
        out["scripts"].update({f"npm run {k}": v for k, v in (data.get("scripts") or {}).items()})
        out["description"] = out["description"] or data.get("description", "")
        out["name"] = out["name"] or data.get("name", "")
        lic = data.get("license", "")
        out["license"] = out["license"] or (lic if isinstance(lic, str) else "")
        for key in ("main", "module"):
            if isinstance(data.get(key), str):
                out["entry_points"].append(data[key].lstrip("./"))
        b = data.get("bin")
        if isinstance(b, str):
            out["entry_points"].append(b.lstrip("./"))
        elif isinstance(b, dict):
            out["entry_points"].extend(v.lstrip("./") for v in b.values() if isinstance(v, str))

    # --- Python ------------------------------------------------------------------
    pp = root / "pyproject.toml"
    if pp.is_file():
        try:
            data = tomllib.loads(_read(pp))
        except tomllib.TOMLDecodeError:
            data = {}
        proj = data.get("project", {})
        add("pip", (_norm(d) for d in proj.get("dependencies", []) or []))
        for group in (proj.get("optional-dependencies") or {}).values():
            add("pip", (_norm(d) for d in group), dev=True)
        poetry = data.get("tool", {}).get("poetry", {})
        add("pip", (k for k in (poetry.get("dependencies") or {}) if k.lower() != "python"))
        add("pip", (poetry.get("dev-dependencies") or {}).keys(), dev=True)
        out["description"] = out["description"] or proj.get("description", "") or poetry.get("description", "")
        out["name"] = out["name"] or proj.get("name", "") or poetry.get("name", "")
        lic = proj.get("license", "")
        if isinstance(lic, dict):
            lic = lic.get("text", "")
        out["license"] = out["license"] or (lic if isinstance(lic, str) else "")
        for k, v in (proj.get("scripts") or {}).items():
            out["scripts"][k] = v
            mod = str(v).split(":")[0].replace(".", "/")
            out["entry_points"].extend([mod + ".py", mod + "/__main__.py", mod + "/__init__.py"])
        for k, v in (poetry.get("scripts") or {}).items():
            out["scripts"][k] = str(v)
    for req in sorted(root.glob("requirements*.txt")):
        names = []
        for line in _read(req).splitlines():
            line = line.split("#", 1)[0].strip()
            if line and not line.startswith(("-", "git+", "http")):
                names.append(_norm(line))
        add("pip", names, dev=any(t in req.name for t in ("dev", "test", "lint")))
    setup_py = root / "setup.py"
    if setup_py.is_file() and "pip" not in out["deps"]:
        m = re.search(r"install_requires\s*=\s*\[([^\]]*)\]", _read(setup_py), re.S)
        if m:
            add("pip", (_norm(x.strip(" '\"\n")) for x in m.group(1).split(",") if x.strip(" '\"\n")))

    # --- Go ----------------------------------------------------------------------
    gm = root / "go.mod"
    if gm.is_file():
        text = _read(gm)
        m = re.search(r"^module\s+(\S+)", text, re.M)
        if m:
            out["name"] = out["name"] or m.group(1).rsplit("/", 1)[-1]
            out["go_module"] = m.group(1)
        names = re.findall(r"^\s*([\w.\-/]+\.[\w.\-/]+)\s+v[\w.\-+]+(?:\s*//\s*indirect)?\s*$", text, re.M)
        direct = [n for n in names if not re.search(re.escape(n) + r"\s+v\S+\s*//\s*indirect", text)]
        add("go", direct)

    # --- Rust --------------------------------------------------------------------
    ct = root / "Cargo.toml"
    if ct.is_file():
        try:
            data = tomllib.loads(_read(ct))
        except tomllib.TOMLDecodeError:
            data = {}
        add("cargo", (data.get("dependencies") or {}).keys())
        add("cargo", (data.get("dev-dependencies") or {}).keys(), dev=True)
        pkg = data.get("package", {})
        out["description"] = out["description"] or pkg.get("description", "")
        out["name"] = out["name"] or pkg.get("name", "")
        out["license"] = out["license"] or pkg.get("license", "")
        out["entry_points"].extend(["src/main.rs", "src/lib.rs"])

    # --- JVM ---------------------------------------------------------------------
    pom = root / "pom.xml"
    if pom.is_file():
        text = _read(pom)
        arts = re.findall(r"<dependency>.*?<artifactId>([^<]+)</artifactId>.*?</dependency>", text, re.S)
        add("maven", arts)
        m = re.search(r"<description>([^<]+)</description>", text)
        if m:
            out["description"] = out["description"] or m.group(1).strip()
        m = re.search(r"<artifactId>([^<]+)</artifactId>", text)
        if m:
            out["name"] = out["name"] or m.group(1).strip()
    for gradle in ("build.gradle", "build.gradle.kts"):
        g = root / gradle
        if g.is_file():
            deps = re.findall(r"""(?:implementation|api|compileOnly|runtimeOnly)\s*\(?\s*['"]([^:'"]+):([^:'"]+)""", _read(g))
            add("gradle", (a for _, a in deps))
            tdeps = re.findall(r"""testImplementation\s*\(?\s*['"]([^:'"]+):([^:'"]+)""", _read(g))
            add("gradle", (a for _, a in tdeps), dev=True)

    # --- Ruby / PHP / Dart -------------------------------------------------------
    gf = root / "Gemfile"
    if gf.is_file():
        add("gem", re.findall(r"""^\s*gem\s+['"]([^'"]+)['"]""", _read(gf), re.M))
    cj = root / "composer.json"
    if cj.is_file():
        try:
            data = json.loads(_read(cj) or "{}")
        except json.JSONDecodeError:
            data = {}
        add("composer", (k for k in (data.get("require") or {}) if k != "php"))
        add("composer", (data.get("require-dev") or {}).keys(), dev=True)
        out["description"] = out["description"] or data.get("description", "")
    ps = root / "pubspec.yaml"
    if ps.is_file():
        text = _read(ps)
        m = re.search(r"^dependencies:\s*\n((?:\s+.+\n?)+)", text, re.M)
        if m:
            add("pub", re.findall(r"^\s{2}([a-z_]\w*):", m.group(1), re.M))

    # --- Make targets as scripts -------------------------------------------------
    mk = root / "Makefile"
    if mk.is_file():
        for t in re.findall(r"^([a-zA-Z][\w-]*):(?!=)", _read(mk), re.M)[:12]:
            out["scripts"].setdefault(f"make {t}", "")
    return out


def detect_frameworks(deps: dict[str, list[str]], dev_deps: dict[str, list[str]]) -> list[str]:
    found: list[str] = []
    for bucket in (deps, dev_deps):
        for names in bucket.values():
            for n in names:
                ln = n.lower()
                key = ln if ln in FRAMEWORKS else None
                if key is None:
                    for fk in FRAMEWORKS:
                        if ln.startswith(fk + "/") or (fk.startswith("spring-boot") and ln.startswith("spring-boot-starter")):
                            key = fk
                            break
                if key and FRAMEWORKS[key] not in found:
                    found.append(FRAMEWORKS[key])
    return found


def detect_ci(root: Path) -> list[str]:
    ci = []
    if (root / ".github" / "workflows").is_dir() and any((root / ".github" / "workflows").iterdir()):
        ci.append("GitHub Actions")
    if (root / ".gitlab-ci.yml").is_file():
        ci.append("GitLab CI")
    if (root / "Jenkinsfile").is_file():
        ci.append("Jenkins")
    if (root / ".circleci").is_dir():
        ci.append("CircleCI")
    if (root / "azure-pipelines.yml").is_file():
        ci.append("Azure Pipelines")
    if (root / ".travis.yml").is_file():
        ci.append("Travis CI")
    return ci
