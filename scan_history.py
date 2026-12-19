"""Scan every reachable Git object and historical path without printing matches."""

from collections import Counter
from pathlib import PurePosixPath
import re
import subprocess
import sys

MAX_BYTES = 2**20
BLOCKED_PARTS = {
    ".env", ".runtime", ".ssh", "evidence", "recordings", "data", "weights",
    "id_rsa", "id_ed25519", "known_hosts", "authorized_keys", "credentials",
}
BLOCKED_SUFFIXES = {
    ".pem", ".key", ".pfx", ".pt", ".pth", ".onnx", ".safetensors", ".bin",
    ".pcd", ".ply", ".las", ".bag", ".db3", ".mp4", ".mov", ".avi", ".mkv",
    ".zip", ".gz", ".tar", ".7z", ".png", ".jpg",
}
PATTERNS = (
    rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----",
    rb"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    rb"AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{20,})\b",
    rb"\b(?:password|passwd|token|secret|api[_-]?key)\s*[:=]\s*"
    rb"""["']?[^\s"',;)\]}]{8,}""",
    rb"\b(?:10|127)\.\d{1,3}\.\d{1,3}\.\d{1,3}\b|"
    rb"\b(?:192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))"
    rb"\.\d{1,3}\.\d{1,3}\b|\b(?:fc|fd)[0-9a-f]{2}:[0-9a-f:]+",
    rb"(?:/(?:home|Users|srv/ai-office|root)/|[A-Z]:\\Users\\)[\w.-]+",
    rb"(?:[a-z][a-z0-9+.-]*://)?[\w.-]+@[\w.-]+",
    rb"^\s*(?:HostName|IdentityFile|ProxyJump|UserKnownHostsFile)\s+\S+|"
    rb"\b(?:ssh|scp|rsync)\s+(?:-\S+\s+)*[^\s]+\s+(?:[\w.-]+:|['\"]?/)",
)
RULES = re.compile(b"|".join(b"(?:" + rule + b")" for rule in PATTERNS),
                   re.IGNORECASE | re.MULTILINE)
APPROVED_MAIL = b"erhu25" + b"@" + b"users.noreply.github.com"


def git(*args: str, data: bytes | None = None) -> bytes:
    return subprocess.run(("git", *args), input=data, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, check=True).stdout


def safe_text(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeError:
        return False
    return not re.search(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", data) and not RULES.search(data)


def safe_path(raw: bytes) -> bool:
    if not safe_text(raw):
        return False
    path = PurePosixPath(raw.decode("utf-8").lower())
    return (
        not any(part in BLOCKED_PARTS or part.startswith(".env.") for part in path.parts)
        and path.suffix not in BLOCKED_SUFFIXES
    )


def main() -> int:
    failures: Counter[str] = Counter()
    refs = git("for-each-ref", "--format=%(refname)").splitlines()
    failures["ref"] = sum(not safe_path(ref) for ref in refs)

    revisions = git("rev-list", "--all").splitlines()
    if not revisions:
        print("scan failed: no reachable commits")
        return 1
    paths = set()
    for revision in revisions:
        entries = git("ls-tree", "-r", "-z", "--full-tree", revision.decode("ascii"))
        for entry in entries.split(b"\0")[:-1]:
            metadata, path = entry.split(b"\t", 1)
            paths.add(path)
            failures["entry_type"] += not metadata.startswith(b"100")
    failures["path"] = sum(not safe_path(path) for path in paths)

    objects = git("rev-list", "--objects", "--all", "--no-object-names")
    details = git("cat-file", "--batch-check", data=objects).splitlines()
    counts: Counter[str] = Counter()
    greatest = 0
    for detail in details:
        oid, kind, size = detail.decode("ascii").split()
        counts[kind] += 1
        length = int(size)
        greatest = max(greatest, length)
        if length > MAX_BYTES:
            failures["size"] += 1
        elif kind in {"blob", "commit", "tag"}:
            content = git("cat-file", kind, oid)
            if kind in {"commit", "tag"}:
                content = re.sub(
                    rb"(?m)^((?:author|committer|tagger) erhu25) <"
                    + re.escape(APPROVED_MAIL)
                    + rb">( \d+ [+-]\d{4})$", rb"\1\2", content,
                )
            failures["content"] += not safe_text(content)

    print(f"refs={len(refs)} commits={len(revisions)} historical_paths={len(paths)}")
    print(f"objects={sum(counts.values())} types={dict(sorted(counts.items()))}")
    print(f"largest_object_bytes={greatest} limit_bytes={MAX_BYTES}")
    print(f"findings={dict(sorted(failures.items()))}")
    return int(any(failures.values()))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.SubprocessError):
        print("scan failed: Git inventory could not be read", file=sys.stderr)
        raise SystemExit(2)
