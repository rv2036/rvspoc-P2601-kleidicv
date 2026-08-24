#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 P2601 contributors
#
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-${ROOT_DIR}/build/rvspoc-pre-submit}"
ARCHIVE="${2:-${OUT_DIR}/kleidicv-pre-submit.tar.gz}"
MANIFEST="${ARCHIVE}.manifest.txt"

fail() {
    echo "rvspoc_prepare_submission: $*" >&2
    exit 1
}

hash_file() {
    local digest
    if command -v sha256sum >/dev/null; then
        digest="$(sha256sum "$1" | awk '{print $1}')"
    else
        digest="$(shasum -a 256 "$1" | awk '{print $1}')"
    fi
    printf '%s  %s\n' "${digest}" "$(basename "$1")"
}

cd "${ROOT_DIR}"
# The Windows checkout may carry CRLF line endings; treat CR at EOL as
# formatting, not as a content whitespace error.
git -c core.whitespace=cr-at-eol diff --check

secret_pattern='-----BEGIN (OPENSSH|RSA|EC|DSA) PRIVATE KEY-----|gh(p|o|s|u|r)_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+'
if command -v rg >/dev/null; then
    if rg -n --hidden --glob '!.git/**' --glob '!build/**' -e "${secret_pattern}" .; then
        fail "possible private key or GitHub token found"
    fi
else
    if grep -R -n -E "${secret_pattern}" --exclude-dir=.git --exclude-dir=build .; then
        fail "possible private key or GitHub token found"
    fi
fi

mkdir -p "${OUT_DIR}"
rm -f "${ARCHIVE}" "${MANIFEST}"

# Package the current non-ignored worktree, including intentional uncommitted
# changes, but excluding .git and ignored build outputs.
git ls-files --cached --others --exclude-standard -z \
    | tar --null -czf "${ARCHIVE}" -T -

tar -tzf "${ARCHIVE}" | grep -Fx 'doc/rvspoc/README.md' >/dev/null \
    || fail "archive is missing doc/rvspoc/README.md"
tar -tzf "${ARCHIVE}" | grep -Fx 'scripts/rvspoc_a210_validate.sh' >/dev/null \
    || fail "archive is missing A210 validation script"

{
    echo "RVSPOC_PRE_SUBMISSION_MANIFEST"
    date -u +%Y-%m-%dT%H:%M:%SZ
    echo "root=${ROOT_DIR}"
    echo "branch=$(git branch --show-current)"
    echo "head=$(git rev-parse HEAD)"
    echo
    echo "git_status:"
    git status --short
    echo
    echo "diff_stat:"
    git diff --stat
    echo
    echo "archive_sha256:"
    hash_file "${ARCHIVE}"
    echo
    echo "archive_entries:"
    tar -tzf "${ARCHIVE}"
} > "${MANIFEST}"

echo "ARCHIVE=${ARCHIVE}"
echo "MANIFEST=${MANIFEST}"
hash_file "${ARCHIVE}"
echo "READY_FOR_HUMAN_REVIEW_ONLY"
