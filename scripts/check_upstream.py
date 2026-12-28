#!/usr/bin/env python3
"""Check the pinned vLLM release against GitHub and PyPI without changing the build."""

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

if __package__:
    from . import build
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build


RELEASE = "https://github.com/vllm-project/vllm/releases/latest"
PYPI = "https://pypi.org/pypi/vllm/json"
ASCEND = "https://github.com/vllm-project/vllm-ascend/commits/main.atom"
STABLE = r"\d+\.\d+\.\d+(?:\.post\d+)?"
MAX_BYTES = 5 * 1024 * 1024


def fetch(url):
    # Public metadata only. No CLI login or tokens, even when running in CI.
    request = Request(url, headers={"User-Agent": "vllm-910a-upstream-check"})
    with urlopen(request, timeout=30) as response:
        if url == RELEASE:
            return response.geturl()  # GitHub redirects to the latest non-prerelease tag.
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"Metadata too large: {url}")
    return data


def latest_release():
    tag = re.fullmatch(rf"https://github\.com/vllm-project/vllm/releases/tag/v({STABLE})", fetch(RELEASE))
    if not tag:
        raise ValueError("GitHub did not resolve to a stable vLLM release")
    data = json.loads(fetch(PYPI))
    info = data["info"]
    if info["name"] != "vllm" or info["version"] != tag[1]:
        raise ValueError("GitHub and PyPI disagree about the latest stable vLLM release")
    if not isinstance(data["urls"], list) or not isinstance(info["yanked"], bool):
        raise ValueError("Invalid PyPI release metadata")
    return tag[1], info["yanked"], data["urls"]


def check_wheel(cfg, version, yanked, files):
    if version != cfg["VLLM_VERSION"]:
        return "version drift: update the lock and rebase the patch series"
    url = cfg["VLLM_WHEEL_URL"]
    name = url.rsplit("/", 1)[-1]
    if not re.fullmatch(rf"vllm-{re.escape(version)}-cp\d+-abi3-manylinux_2_28_aarch64\.whl", name):
        return "not a matching ARM64 wheel"
    matches = [entry for entry in files if entry["filename"] == name]
    if len(matches) != 1:
        return "locked wheel missing or ambiguous on PyPI"
    wheel = matches[0]
    if yanked or wheel["yanked"] is not False:
        return "release or wheel yanked"
    if not url.startswith("https://files.pythonhosted.org/") or wheel["url"] != url:
        return "wheel URL mismatch"
    if wheel["digests"]["sha256"] != cfg["VLLM_WHEEL_SHA256"]:
        return "wheel SHA-256 mismatch"
    return None


def plugin_head():
    # The public Atom feed does not require a REST API quota or a git checkout.
    feed = ET.fromstring(fetch(ASCEND))
    entry = feed.findtext("{*}entry/{*}id", default="")
    match = re.fullmatch(r"tag:github\.com,2008:Grit::Commit/([a-f0-9]{40})", entry)
    if not match:
        raise ValueError("Cannot identify the vllm-ascend/main commit")
    return match[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog="Exit: 0 match, 1 drift, 2 unable to verify.")
    parser.add_argument("--strict-ascend", action="store_true", help="also require the plugin's main HEAD")
    args = parser.parse_args(argv)
    try:
        cfg = build.release()
        version, yanked, files = latest_release()
        print(f"vLLM: GitHub + PyPI = {version}; locked = {cfg['VLLM_VERSION']}")
        mismatch = check_wheel(cfg, version, yanked, files)
        if mismatch:
            print(f"DRIFT: {mismatch}", file=sys.stderr)
            return 1
        print("ARM64: PyPI filename, URL and SHA-256 match; not yanked")
        head = plugin_head()
        locked = cfg["VLLM_ASCEND_COMMIT"]
        print(f"vllm-ascend: main = {head}; locked = {locked}")
        if head != locked:
            print(f"Compare: https://github.com/vllm-project/vllm-ascend/compare/{locked}...{head}")
            if args.strict_ascend:
                return 1
            print("Plugin difference is advisory; --strict-ascend requires both to match.")
        return 0
    except (OSError, HTTPException, ValueError, KeyError, TypeError, ET.ParseError) as error:
        print(f"Cannot verify upstream: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
