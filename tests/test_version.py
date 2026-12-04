from importlib.metadata import version
from pathlib import Path

from onyx import __version__, cli


def test_cli_and_package_version_match(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["onyx", "--version"])

    cli.main()

    assert version("onyx-infer") == __version__
    assert capsys.readouterr().out == f"onyx-infer {__version__}\n"


def test_source_version_matches_public_docs():
    root = Path(__file__).resolve().parents[1]
    version_labels = {
        "README.md": f"Source version {__version__}",
        "README.zh-CN.md": f"源码版本 {__version__}",
        "site/index.html": f"Source version {__version__}",
    }

    for filename, label in version_labels.items():
        assert label in (root / filename).read_text(encoding="utf-8"), filename
