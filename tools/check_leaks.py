#!/usr/bin/env python3
"""Fail if any environment-specific identifier, secret, or private path would enter git.

Checks both:
  1. Built-in regex patterns (Azure UUIDs, AKS VMSS hostnames, local macOS/Linux home paths,
     non-placeholder *.azurecr.io names, API/GitHub/SAS/PEM secrets, non-noreply commit emails).
  2. Every environment-specific value loaded from gitignored `.env` (if present).

Never prints raw secret values in diagnostics; all matches are redacted before logging.

Usage:
  python3 tools/check_leaks.py --worktree  check all non-ignored working-tree files
  python3 tools/check_leaks.py --staged    check staged paths and contents (pre-commit)
  python3 tools/check_leaks.py --history   check all reachable blobs and commits (pre-push)
"""

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EMAIL_SUFFIX = "@users.noreply.github.com"
MIN_LEN = 4

PLACEHOLDER_ALLOWLIST = {
    "00000000-0000-0000-0000-000000000000",
    "aks-gpupool-00000000-vmss000000",
    "aks-gpupool-00000000-vmss000001",
    "mypremiumacr.azurecr.io",
    "/Users/my-user",
}

BUILTIN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("azure_vmss_node", re.compile(r"aks-[a-z0-9]+-[0-9]{6,}-vmss[0-9]{6}", re.I)),
    ("acr_host", re.compile(r"[a-z0-9][a-z0-9-]{2,}\.azurecr\.io", re.I)),
    ("local_home_path", re.compile(r"(?:/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+)")),
    (
        "api_or_token_secret",
        re.compile(
            r"(?<![A-Za-z0-9])(?:sk-(?:ant-|proj-|or-v1-)?[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,}|"
            r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[0-9A-Za-z_-]{30,})(?![A-Za-z0-9])"
        ),
    ),
    ("azure_sas_sig", re.compile(r"[?&]sig=[A-Za-z0-9%+/=]{20,}", re.I)),
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    (
        "azure_sub_uuid",
        re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I),
    ),
]

SKIP_ENV_KEYS = {
    "BENCH_NAMESPACE",
    "BENCH_CLOUD_REGION",
    "BENCH_GPU_SKU",
    "BENCH_ACR_SCOPE_MAP",
    "BENCH_ACR_TOKEN",
    "BENCH_PULL_SECRET",
    "BENCH_STORAGE_CONTAINER",
    "BENCH_VLLM_SOURCE_IMAGE",
    "BENCH_VLLM_IMAGE_REPO",
    "BENCH_VLLM_IMAGE_TAG",
}


def redact(value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"<redacted len={len(value)} sha256={digest}>"


def is_secret_env_path(rel_path: str) -> bool:
    name = Path(rel_path).name
    return name == ".env" or (name.startswith(".env.") and name != ".env.example")


def resolve_env_file(repo: Path = REPO) -> Path:
    direct = repo / ".env"
    if direct.exists():
        return direct
    try:
        common = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        common_path = Path(common)
        if not common_path.is_absolute():
            common_path = (repo / common_path).resolve()
        fallback = common_path.parent / ".env"
        if fallback.exists():
            return fallback
    except Exception:
        pass
    return direct


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        v = v.strip().strip('"').strip("'")
        if v:
            values[k.strip()] = v
    return values


def collect_needles(values: dict[str, str]) -> list[str]:
    found: set[str] = set()
    allow_low = {p.lower() for p in PLACEHOLDER_ALLOWLIST}
    for key, value in values.items():
        if key in SKIP_ENV_KEYS:
            continue
        is_sensitive_key = (
            key.startswith("BENCH_")
            or key.endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_KEY", "_SAS"))
        )
        if not is_sensitive_key:
            continue
        for part in value.replace("=", ",").split(","):
            part = part.strip().lower()
            if len(part) >= MIN_LEN and part not in allow_low:
                found.add(part)
    return sorted(found)


def scan_bytes(data: bytes, needles: list[str], rel_path: str = "") -> list[str]:
    problems: list[str] = []
    low = data.lower()
    for n in needles:
        if n.encode() in low:
            problems.append(f"contains private .env value ({redact(n)})")

    text = data.decode("utf-8", errors="ignore")
    allow_low = {p.lower() for p in PLACEHOLDER_ALLOWLIST}
    for label, pattern in BUILTIN_PATTERNS:
        for match in pattern.findall(text):
            if match in PLACEHOLDER_ALLOWLIST or match.lower() in allow_low:
                continue
            problems.append(f"matches built-in leak pattern {label} ({redact(match)})")
    return problems


def safe_path_label(name: str, needles: list[str]) -> str:
    if scan_bytes(name.encode(), needles, name):
        return f"<redacted-path {redact(name)}>"
    return name


def git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        input=stdin,
        capture_output=True,
        check=True,
    ).stdout


def check_worktree(repo: Path, needles: list[str]) -> list[str]:
    problems: list[str] = []
    out = git(repo, "ls-files", "--cached", "--others", "--exclude-standard", "-z").decode()
    for name in filter(None, out.split("\0")):
        label = safe_path_label(name, needles)
        if is_secret_env_path(name):
            problems.append(f"unignored secret env file: {label}")
            continue
        fp = repo / name
        if not fp.is_file():
            continue
        for p in scan_bytes(name.encode(), needles, name):
            problems.append(f"worktree path {label}: {p}")
        for p in scan_bytes(fp.read_bytes(), needles, name):
            problems.append(f"worktree {label}: {p}")
    return problems


def check_staged(repo: Path, needles: list[str]) -> list[str]:
    problems: list[str] = []
    out = git(repo, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").decode()
    for name in filter(None, out.split("\0")):
        label = safe_path_label(name, needles)
        if is_secret_env_path(name):
            problems.append(f"refusing to commit secret env file: {label}")
            continue
        for p in scan_bytes(name.encode(), needles, name):
            problems.append(f"staged path {label}: {p}")
        for p in scan_bytes(git(repo, "show", f":{name}"), needles, name):
            problems.append(f"staged {label}: {p}")
    return problems


def check_history(repo: Path, needles: list[str], extra_revs: list[str] | None = None) -> list[str]:
    problems: list[str] = []
    paths: dict[str, str] = {}
    rev_args = ["rev-list", "--objects", "--branches", "--tags", "--remotes"]
    # Always include HEAD (covers detached HEAD commits) plus any explicit pre-push object IDs.
    head_ok = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
    )
    if head_ok.returncode == 0:
        rev_args.append("HEAD")
    if extra_revs:
        rev_args.extend(r for r in extra_revs if r and set(r) != {"0"})
    rev_out = git(repo, *rev_args).decode()
    if not rev_out.strip():
        return problems
    # Scan every reachable commit's complete tree paths so duplicate-content paths are never skipped.
    commit_shas = git(repo, "rev-list", *rev_args[2:]).decode().splitlines()
    seen_tree_paths: set[str] = set()
    for csha in commit_shas:
        tree_out = git(repo, "ls-tree", "-r", "--name-only", "-z", csha).decode()
        for tpath in filter(None, tree_out.split("\0")):
            if tpath in seen_tree_paths:
                continue
            seen_tree_paths.add(tpath)
            tlabel = safe_path_label(tpath, needles)
            if is_secret_env_path(tpath):
                problems.append(f"history tree contains secret env file: {tlabel}")
            for p in scan_bytes(tpath.encode(), needles, tpath):
                problems.append(f"tree path {tlabel}: {p}")
    for line in rev_out.splitlines():
        sha, _, path = line.partition(" ")
        paths[sha] = path
    batch = git(repo, "cat-file", "--batch", stdin=("\n".join(paths) + "\n").encode())
    pos = 0
    while pos < len(batch):
        end = batch.index(b"\n", pos)
        sha, kind, size = batch[pos:end].decode().split()
        body = batch[end + 1 : end + 1 + int(size)]
        pos = end + 2 + int(size)
        if kind == "blob":
            rel = paths.get(sha, "")
            label = safe_path_label(rel, needles) if rel else sha[:8]
            for p in scan_bytes(body, needles, rel):
                problems.append(f"{label} ({sha[:8]}): {p}")
        elif kind == "commit":
            head, _, message = body.partition(b"\n\n")
            for row in head.decode(errors="replace").splitlines():
                if row.startswith(("author ", "committer ")):
                    email = row[row.find("<") + 1 : row.find(">")]
                    if not email.endswith(EMAIL_SUFFIX):
                        problems.append(
                            f"commit {sha[:8]} email is not a GitHub noreply address ({redact(email)})"
                        )
            for p in scan_bytes(message, needles, "commit-message"):
                problems.append(f"commit {sha[:8]} message: {p}")
    return problems


def parse_pre_push_stdin(raw: str) -> list[str]:
    revs: list[str] = []
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) >= 2 and set(parts[1]) != {"0"}:
            revs.append(parts[1])
    return revs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worktree", action="store_true")
    ap.add_argument("--staged", action="store_true")
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--pre-push", action="store_true")
    ap.add_argument("--repo", type=Path, default=REPO)
    args = ap.parse_args()
    repo = args.repo.resolve()
    env_path = resolve_env_file(repo)
    needles = collect_needles(read_env(env_path))
    if args.worktree:
        problems = check_worktree(repo, needles)
        mode = "working tree"
    elif args.staged:
        problems = check_staged(repo, needles)
        mode = "staged files"
    elif args.pre_push:
        extra = parse_pre_push_stdin(sys.stdin.read())
        problems = check_history(repo, needles, extra_revs=extra)
        mode = f"pre-push ({len(extra)} pushed ref(s) + reachable history)"
    else:
        problems = check_history(repo, needles)
        mode = "all reachable history"
    for p in problems:
        print("check_leaks:", p, file=sys.stderr)
    if problems:
        sys.exit(f"check_leaks: {len(problems)} problem(s); scrub before committing.")
    env_note = f"{len(needles)} .env terms" if needles else "built-in patterns only (.env absent)"
    print(f"check_leaks: clean ({mode}, {env_note})")


if __name__ == "__main__":
    main()
