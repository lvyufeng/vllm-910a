"""Offline checks for the release, PyPI artifact and advisory plugin comparison."""

import io
import json
from urllib.error import URLError

import pytest

from scripts import check_upstream as check


@pytest.fixture
def metadata(monkeypatch):
    cfg = check.build.release()
    release = cfg["VLLM_VERSION"]
    wheel = {
        "filename": cfg["VLLM_WHEEL_URL"].rsplit("/", 1)[1],
        "url": cfg["VLLM_WHEEL_URL"],
        "digests": {"sha256": cfg["VLLM_WHEEL_SHA256"]},
        "yanked": False,
    }
    pypi = {"info": {"name": "vllm", "version": release, "yanked": False}, "urls": [wheel]}
    routes = {
        check.RELEASE: f"https://github.com/vllm-project/vllm/releases/tag/v{release}",
        check.PYPI: pypi,
        check.ASCEND: (
            '<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
            f"<id>tag:github.com,2008:Grit::Commit/{cfg['VLLM_ASCEND_COMMIT']}</id></entry></feed>"
        ),
    }
    monkeypatch.setenv("GITHUB_TOKEN", "not-a-real-token")

    def respond(request, timeout):
        assert not request.has_header("Authorization") and timeout > 0
        payload = routes[request.full_url]
        if isinstance(payload, Exception):
            raise payload
        if isinstance(payload, dict):
            payload = json.dumps(payload)
        response = io.BytesIO(payload.encode())
        response.geturl = lambda: payload
        return response

    monkeypatch.setattr(check, "urlopen", respond)
    return routes


def test_current_release_and_plugin_match(metadata, capsys):
    assert check.main(["--strict-ascend"]) == 0
    assert "SHA-256 match" in capsys.readouterr().out


def test_next_release_requires_explicit_upgrade(metadata):
    metadata[check.RELEASE] = "https://github.com/vllm-project/vllm/releases/tag/v999.0.0"
    metadata[check.PYPI]["info"]["version"] = "999.0.0"
    assert check.main([]) == 1


@pytest.mark.parametrize("change", ["sha256", "url", "yanked", "removed", "duplicate", "release"])
def test_wheel_drift(metadata, change):
    data = metadata[check.PYPI]
    wheel = data["urls"][0]
    if change == "sha256":
        wheel["digests"]["sha256"] = "0" * 64
    elif change == "url":
        wheel["url"] = "https://example.invalid/" + wheel["filename"]
    elif change == "yanked":
        wheel["yanked"] = True
    elif change == "removed":
        data["urls"].clear()
    elif change == "duplicate":
        data["urls"].append(wheel)
    else:
        data["info"]["yanked"] = True
    assert check.main([]) == 1


def test_wrong_architecture_even_if_listed(metadata, monkeypatch):
    cfg = check.build.release()
    wheel = metadata[check.PYPI]["urls"][0]
    cfg["VLLM_WHEEL_URL"] = wheel["url"] = wheel["url"].replace("aarch64", "x86_64")
    wheel["filename"] = wheel["filename"].replace("aarch64", "x86_64")
    monkeypatch.setattr(check.build, "release", lambda: cfg)
    assert check.main([]) == 1


def test_moving_plugin_head_is_advisory(metadata, capsys):
    locked = check.build.release()["VLLM_ASCEND_COMMIT"]
    metadata[check.ASCEND] = metadata[check.ASCEND].replace(locked, "1" * 40)
    assert check.main([]) == 0
    assert f"compare/{locked}..." in capsys.readouterr().out
    assert check.main(["--strict-ascend"]) == 1


@pytest.mark.parametrize(
    "url,value",
    [
        (check.RELEASE, "https://github.com/vllm-project/vllm/releases/tag/v0.36.0rc1"),
        (check.RELEASE, "https://github.com/vllm-project/vllm/releases/tag/v999.0.0"),
        (check.RELEASE, "https://example.invalid/vllm-project/vllm/releases/tag/v0.36.0"),
        (check.PYPI, "not json"),
        (check.PYPI, URLError("offline")),
        (check.PYPI, {}),
        (check.ASCEND, "<feed/>"),
        (check.ASCEND, "not xml"),
    ],
)
def test_bad_metadata_is_not_a_match(metadata, url, value, capsys):
    metadata[url] = value
    assert check.main([]) == 2
    assert "Cannot verify" in capsys.readouterr().err
