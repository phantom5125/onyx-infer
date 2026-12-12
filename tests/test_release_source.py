import json
import subprocess

import pytest

from tools import build_release_benchmarks as release


def test_published_record_and_candidate_are_checked_independently(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "MEASUREMENT_PATHS", ("runtime",))

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
                       check=True, cwd=tmp_path)

    git("init", "-q")
    code = tmp_path / "runtime/engine.mm"
    code.parent.mkdir()
    code.write_text("baseline")
    git("add", "runtime")
    data = {"release": "v1", "source_sha256": release.source_digest()}
    report = tmp_path / release.EVIDENCE
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps(data))
    git("add", release.EVIDENCE)
    git("commit", "-qm", "baseline")
    git("tag", "v1")

    code.write_text("development")
    release.check_source(data, "1", published=True)
    with pytest.raises(ValueError, match="measurement source"):
        release.check_source(data, "1", published=False)
    with pytest.raises(ValueError, match="measurement source"):
        release.check_source(dict(data, release="v2"), "2", published=True)
    with pytest.raises(ValueError, match="version"):
        release.check_source(data, "2", published=True)
    report.write_text(json.dumps(dict(data, samples=[])))
    with pytest.raises(ValueError, match="Published evidence"):
        release.check_source(json.loads(report.read_text()), "1", published=True)
