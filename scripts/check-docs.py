#!/usr/bin/env python3
"""Check repository-owned Markdown destinations without network access."""
import argparse
import hashlib
import html
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

PROPOSAL_SHA = "e04572ff25c49e8d73a735460cf433e362f3197b54063e8e59834a38befc06f3"


def prose(text):
    lines = []
    fence = None
    for line in text.splitlines():
        marker = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        if marker:
            run = marker[1]
            if fence is None:
                fence = run
            elif run[0] == fence[0] and len(run) >= len(fence):
                fence = None
            lines.append("")
        else:
            lines.append(line if fence is None else "")
    return "\n".join(lines)


def anchors(text):
    found = set()
    counts = {}
    for heading in re.findall(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", prose(text), re.M):
        heading = re.sub(r"!?\[([^\]]+)\]\([^)]*\)", r"\1", heading)
        heading = html.unescape(re.sub(r"<[^>]+>", "", heading)).lower()
        slug = "".join(c for c in heading if c.isalnum() or c in "_- ").replace(" ", "-")
        suffix = counts.get(slug, 0)
        candidate = slug if suffix == 0 else f"{slug}-{suffix}"
        while candidate in found:
            suffix += 1
            candidate = f"{slug}-{suffix}"
        counts[slug] = suffix + 1
        found.add(candidate)
    found.update(re.findall(r'<(?:a|h[1-6])\b[^>]*(?:id|name)=["\']([^"\']+)', prose(text), re.I))
    return found


def destinations(text):
    text = prose(text)
    definitions = dict(re.findall(r'^\s{0,3}\[([^\]]+)\]:\s*<?([^\s>]+)>?', text, re.M))
    definitions = {k.casefold(): v for k, v in definitions.items()}
    for value in definitions.values():
        yield value
    # Code spans are not Markdown links. Preserve link text and destinations elsewhere.
    text = re.sub(r"(`+).*?\1", "", text)
    for match in re.finditer(r'!?\[[^\]\n]*\]\(\s*(<[^>]+>|[^\s)]+)(?:\s+["\'][^\n]*?["\'])?\s*\)', text):
        yield match[1].strip("<>")
    for match in re.finditer(r'!?\[([^\]\n]+)\]\[([^\]\n]*)\]', text):
        key = (match[2] or match[1]).casefold()
        yield definitions.get(key, f"__undefined_reference__/{key}")
    for match in re.finditer(r'<(?:img|a)\b[^>]*(?:src|href)=["\']([^"\']+)', text, re.I):
        yield match[1]


def check(root, files, frozen=True):
    errors = []
    for file in files:
        for value in destinations(file.read_text(encoding="utf-8")):
            value = html.unescape(value)
            parsed = urlsplit(value)
            if parsed.scheme or parsed.netloc:
                continue
            target = (file.parent / unquote(parsed.path)).resolve() if parsed.path else file.resolve()
            if not target.is_relative_to(root.resolve()):
                errors.append(f"{file.relative_to(root)}: destination escapes repository: {value}")
            elif not target.exists():
                errors.append(f"{file.relative_to(root)}: missing file: {value}")
            elif parsed.fragment and target.suffix.lower() == ".md":
                if unquote(parsed.fragment) not in anchors(target.read_text(encoding="utf-8")):
                    errors.append(f"{file.relative_to(root)}: missing anchor: {value}")
    for svg in root.glob("docs/**/*.svg"):
        try:
            tree = ET.parse(svg)
            for element in tree.iter():
                for key, value in element.attrib.items():
                    if key.rsplit("}", 1)[-1] != "href":
                        continue
                    parsed = urlsplit(value)
                    if parsed.scheme or parsed.netloc or not parsed.path:
                        continue
                    target = (svg.parent / unquote(parsed.path)).resolve()
                    if not target.is_relative_to(root.resolve()) or not target.exists():
                        errors.append(f"{svg.relative_to(root)}: missing SVG asset: {value}")
        except ET.ParseError as exc:
            errors.append(f"{svg.relative_to(root)}: invalid SVG: {exc}")
    if frozen:
        for name in ("docs/proposal.pdf", "docs/research/proposal.pdf"):
            file = root / name
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != PROPOSAL_SHA:
                errors.append(f"{name}: frozen proposal hash mismatch")
    return errors


def self_test():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        page = root / "README.md"
        (root / "asset.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
        page.write_text('# Heading\n# Heading\n[ok](#heading-1)\n![asset](asset.svg)\n```md\n[ignored](absent.md)\n```\n')
        assert not check(root, [page], frozen=False), "valid links or fenced example rejected"
        page.write_text(page.read_text() + '[bad file](absent.md)\n[bad anchor](#absent)\n')
        errors = check(root, [page], frozen=False)
        assert len(errors) == 2 and any("missing file" in e for e in errors) and any("missing anchor" in e for e in errors), errors
    print("PASS: valid links, duplicate anchors, fenced examples, broken file, and broken anchor fixtures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    root = Path(__file__).resolve().parent.parent
    names = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root).decode().split("\0")
    files = sorted({root / n for n in names if n.endswith(".md") and (root / n).is_file()})
    errors = check(root, files)
    if errors:
        print("\n".join(errors))
        return 1
    print(f"PASS: {len(files)} Markdown files; local destinations, anchors, SVG syntax, and frozen proposal hashes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
