from repo2demo.analyzer import analyze
from repo2demo.analyzer.generic import analyze_generic


def test_languages_and_counts(sample_repo):
    p = analyze(sample_repo)
    assert p.name == "tasky"
    assert p.primary_language == "Python"
    assert "JavaScript" in p.languages
    assert p.total_lines > 30
    assert p.description == "A tiny task tracker"


def test_python_symbols(sample_repo):
    p = analyze(sample_repo)
    store = p.file("tasky/store.py")
    names = {(s.kind, s.name, s.parent) for s in store.symbols}
    assert ("class", "TaskStore", None) in names
    assert ("method", "add", "TaskStore") in names
    add = next(s for s in store.symbols if s.name == "add")
    assert add.doc == "Insert a new task and return it."
    assert add.end_line and add.end_line > add.line
    assert "title: str" in add.signature


def test_module_graph_and_entry_points(sample_repo):
    p = analyze(sample_repo)
    assert ("tasky/store.py", "tasky/models.py") in p.module_graph  # relative import
    assert ("tasky/cli.py", "tasky/store.py") in p.module_graph  # absolute import
    assert ("web/server.js", "web/format.js") in p.module_graph  # require('./format')
    assert "tasky/cli.py" in p.entry_points
    top3 = [f.path for f in p.ranked_files()[:3]]
    assert "tasky/cli.py" in top3 and "tests/test_store.py" not in top3


def test_manifests_and_frameworks(sample_repo):
    p = analyze(sample_repo)
    assert "flask" in p.dependencies["pip"]
    assert "pytest" in p.dev_dependencies["pip"]
    assert "Flask" in p.frameworks and "Click" in p.frameworks
    assert "pytest" not in p.runtime_frameworks()
    assert p.has_tests
    assert p.file("tests/test_store.py").is_test


def test_js_symbols():
    code = "class A {\n  run(x) {\n    return x;\n  }\n}\nexport async function go(a, b) {\n  return 1;\n}\nconst f = (y) => y * 2;\n"
    syms, imps, _ = analyze_generic(code, "a.js", "JavaScript")
    kinds = {(s.kind, s.name) for s in syms}
    assert ("class", "A") in kinds and ("method", "run") in kinds
    assert ("function", "go") in kinds and ("function", "f") in kinds
    go = next(s for s in syms if s.name == "go")
    assert go.end_line == 8


def test_go_and_rust_symbols():
    go = 'package main\n\nimport (\n  "fmt"\n)\n\n// Server serves.\ntype Server struct {\n}\n\nfunc (s *Server) Run() error {\n  return nil\n}\n'
    syms, imps, _ = analyze_generic(go, "main.go", "Go")
    assert "fmt" in imps
    run = next(s for s in syms if s.name == "Run")
    assert run.kind == "method" and run.parent == "Server"
    server = next(s for s in syms if s.name == "Server")
    assert server.doc == "Server serves."
    rs = "pub struct Engine {}\n\npub fn start(e: &Engine) -> bool {\n    true\n}\n"
    syms, _, _ = analyze_generic(rs, "lib.rs", "Rust")
    assert {"Engine", "start"} <= {s.name for s in syms}


def test_ignores_vendor_dirs(sample_repo):
    nm = sample_repo / "node_modules" / "x"
    nm.mkdir(parents=True)
    (nm / "index.js").write_text("function big() {}\n" * 100)
    p = analyze(sample_repo)
    assert not any(f.path.startswith("node_modules") for f in p.files)
