#!/usr/bin/env python3
"""Refresh the framework and catalog blocks of README.md from live GitHub data.

Needs an authenticated `gh` CLI. Standard library only.
"""
import datetime as dt
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = "repos/josephmisiti/awesome-machine-learning/contents/README.md"
STALE_DAYS = 730
BATCH = 50

ENTRY = re.compile(r"^\s*(?:[*-]\s+)+\[([^\]]+)\]\((\S+?)\)")
REPO = re.compile(r"^https?://(?:www\.)?github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?(?:[/#?].*)?$")
NOT_OWNERS = {"topics", "collections", "features", "apps", "marketplace", "sponsors", "orgs", "users"}
NOT_LANGUAGES = {"Table of Contents", "Books", "Credits", "IMPORTANT NOTE ON PRs:", "Star History"}


def parse(markdown, skipped=None):
    entries, lang, category = [], None, ""
    for line in markdown.splitlines():
        heading = re.match(r"^(#{1,6})\s+(.*?)\s*$", line)
        if heading:
            level, title = len(heading[1]), heading[2]
            if level <= 2:
                lang = title if level == 2 and title not in NOT_LANGUAGES else None
                category = ""
            else:
                category = title
            continue
        match = ENTRY.match(line)
        if lang and match:
            entries.append({"lang": lang, "category": category, "name": match[1], "url": match[2],
                            "deprecated": "[deprecated]" in line.lower()})
        elif lang and skipped is not None and "](http" in line:
            skipped.append(line)
    return entries


def github_repo(url):
    match = REPO.match(url)
    if not match or match[1].lower() in NOT_OWNERS:
        return None
    return f"{match[1]}/{match[2]}"


def alive(status, today):
    if not status or status["isArchived"] or not status["defaultBranchRef"]:
        return False
    committed = status["defaultBranchRef"]["target"]["committedDate"]
    return (today - dt.date.fromisoformat(committed[:10])).days <= STALE_DAYS


def facts(status):
    info = status.get("licenseInfo")
    if not info:
        license_id = "not detected"
    else:
        license_id = "see repo" if info["spdxId"] == "NOASSERTION" else info["spdxId"]
    stars = status["stargazerCount"]
    return (f"{stars / 1000:.1f}k" if stars >= 1000 else str(stars)), license_id


def read_batch(repos, body):
    # A partial NOT_FOUND is a real answer; anything else must not look like "repo is gone".
    errors = body.get("errors", [])
    if "data" not in body or not body["data"] or any(e.get("type") != "NOT_FOUND" for e in errors):
        raise RuntimeError(f"GitHub API error: {errors or body.get('message')}")
    return {repo: body["data"].get(f"r{i}") for i, repo in enumerate(repos)}


def replace_block(text, name, body):
    start, end = f"<!-- {name}:start -->\n", f"<!-- {name}:end -->"
    head, found_start, rest = text.partition(start)
    _, found_end, tail = rest.partition(end)
    if not found_start or not found_end:
        raise RuntimeError(f"README markers for {name!r} are missing")
    return head + start + body + end + tail


def fetch_statuses(repos):
    fields = ("isArchived stargazerCount licenseInfo{spdxId} "
              "defaultBranchRef{target{... on Commit{committedDate}}}")
    statuses = {}
    for start in range(0, len(repos), BATCH):
        chunk = repos[start:start + BATCH]
        # owner/name are limited to [\w.-] by REPO, so they are safe to inline.
        query = " ".join(
            'r{}: repository(owner:"{}", name:"{}"){{{}}}'.format(i, *repo.split("/"), fields)
            for i, repo in enumerate(chunk)
        )
        result = subprocess.run(["gh", "api", "graphql", "-f", f"query={{{query}}}"],
                                capture_output=True, text=True)
        if not result.stdout.strip():
            raise RuntimeError(f"gh failed: {result.stderr.strip()}")
        statuses.update(read_batch(chunk, json.loads(result.stdout)))
    return statuses


def render_catalog(entries, statuses, today):
    lines, seen, kept = [], None, 0
    for entry in entries:
        repo = github_repo(entry["url"])
        if entry["deprecated"] or (repo and not alive(statuses.get(repo), today)):
            continue
        group = (entry["lang"], entry["category"])
        if group != seen:
            if seen is None or seen[0] != group[0]:
                lines += ["", f"### {group[0]}"]
            if group[1]:
                lines += ["", f"#### {group[1]}"]
            lines.append("")
            seen = group
        note = " ⚠️"
        if repo:
            stars, license_id = facts(statuses[repo])
            note = f" · ⭐ {stars} · {license_id}"
        lines.append(f"- [{entry['name']}]({entry['url']}){note}")
        kept += 1
    return "\n".join(lines) + "\n", kept


def render_frameworks(rows, statuses, today):
    lines, section = [], None
    for row_section, name, repo, desc in rows:
        if row_section != section:
            section = row_section
            lines += ["", f"### {section}", "",
                      "| Tool | What it is | ⭐ | License | Last commit | Activity |",
                      "|---|---|---|---|---|---|"]
        status = statuses.get(repo)
        if not status:
            raise RuntimeError(f"curated repo not found: {repo}")
        stars, license_id = facts(status)
        branch = status["defaultBranchRef"]
        committed = branch["target"]["committedDate"][:10] if branch else "—"
        state = "archived" if status["isArchived"] else "active" if alive(status, today) else "no commits for 2+ years"
        lines.append(f"| [{name}](https://github.com/{repo}) | {desc} | "
                     f"{stars} | {license_id} | {committed} | {state} |")
    return "\n".join(lines) + "\n"


def main():
    today = dt.date.today()
    markdown = subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github.raw", SOURCE],
                              capture_output=True, text=True, check=True).stdout
    skipped = []
    entries = parse(markdown, skipped)
    for line in skipped:
        print(f"not parsed: {line.strip()}")
    rows = [line.split("\t") for line in
            (ROOT / "data/frameworks.tsv").read_text(encoding="utf-8").splitlines() if line]
    repos = {github_repo(e["url"]) for e in entries if not e["deprecated"]} - {None}
    statuses = fetch_statuses(sorted(repos | {row[2] for row in rows}))
    catalog, kept = render_catalog(entries, statuses, today)
    if not entries or not kept:
        raise RuntimeError("source parsed to nothing, refusing to overwrite the catalog")

    head = (f"Collected {today} from [awesome-machine-learning](https://github.com/josephmisiti/awesome-machine-learning) "
            f"(names and links; descriptions were not copied). Kept {kept} of {len(entries)} entries: removed those "
            f"marked Deprecated, archived or deleted repositories, and those with no commits for over "
            f"{STALE_DAYS // 365} years. ⚠️ means not a GitHub repository, so activity was not checked.\n")
    catalog = head + catalog
    head = (f"Selected by hand. Stars, license, last commit date and activity come from the GitHub API on {today}. "
            f"Check the license in the repository itself before using a tool in a product: model weights often have "
            f"a different license than the code.\n")
    frameworks = head + render_frameworks(rows, statuses, today)
    readme = ROOT / "README.md"
    text = replace_block(readme.read_text(encoding="utf-8"), "frameworks", frameworks)
    readme.write_text(replace_block(text, "catalog", catalog), encoding="utf-8")
    print(f"catalog: {kept}/{len(entries)} entries, curated: {len(rows)} tools")


if __name__ == "__main__":
    main()
