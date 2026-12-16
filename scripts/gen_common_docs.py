#!/usr/bin/env python3
"""Extract documented types, constants, and helper functions from examples/common.ulam
into a GitHub-flavored Markdown index and reference (docs/common_helpers.md).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re


SECTION_RE = re.compile(r"^//\s*---\s*(.+?)\s*---\s*$")
DECL_RE = re.compile(r"^(type|let|fn)\s+([A-Za-z_][A-Za-z0-9_]*)\b")


@dataclass
class DocItem:
    section: str
    kind: str
    name: str
    signature: str
    doc: str
    start_line: int
    end_line: int


def github_anchor(title: str) -> str:
    anchor = title.lower()
    anchor = re.sub(r"[^a-z0-9 _-]", "", anchor)
    anchor = anchor.replace(" ", "-")
    return anchor


def parse_ulam_docs(source_text: str) -> list[DocItem]:
    lines = source_text.splitlines()
    items: list[DocItem] = []
    current_section = "General"
    doc_lines: list[str] = []

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()

        sec_match = SECTION_RE.match(stripped)
        if sec_match:
            current_section = sec_match.group(1)
            doc_lines.clear()
            i += 1
            continue

        if stripped.startswith("///"):
            doc_lines.append(stripped[3:].strip())
            i += 1
            continue

        decl_match = DECL_RE.match(stripped)
        if decl_match:
            kind, name = decl_match.group(1), decl_match.group(2)
            start_line = i + 1

            if kind == "type":
                buf = [lines[i]]
                while ";" not in buf[-1] and i + 1 < len(lines):
                    i += 1
                    buf.append(lines[i])
                end_line = i + 1
                raw = " ".join(part.strip() for part in buf).rstrip(";")
                rhs = raw.split("=", 1)[1].strip() if "=" in raw else raw
                rhs = re.sub(r"\(\s+", "(", rhs)
                rhs = re.sub(r",\s*\)", ")", rhs)
                signature = f"= {rhs}"
            elif kind == "let":
                buf = [lines[i]]
                while ";" not in buf[-1] and i + 1 < len(lines):
                    i += 1
                    buf.append(lines[i])
                end_line = i + 1
                raw = " ".join(part.strip() for part in buf).rstrip(";")
                lhs = raw.split("=", 1)[0].strip()
                ty = lhs.split(":", 1)[1].strip() if ":" in lhs else ""
                signature = f": {ty}" if ty else ""
            else:  # fn
                sig_parts = [stripped]
                while "{" not in lines[i] and "->" not in lines[i] and i + 1 < len(lines):
                    i += 1
                    sig_parts.append(lines[i].strip())
                sig_raw = " ".join(sig_parts)
                # Strip body after `{` or `=` (whichever comes first after `->`)
                if "->" in sig_raw:
                    head, tail = sig_raw.split("->", 1)
                    brace_idx = tail.find("{")
                    eq_idx = tail.find("=")
                    cut_candidates = [idx for idx in (brace_idx, eq_idx) if idx != -1]
                    if cut_candidates:
                        ret_type = tail[: min(cut_candidates)].strip()
                        sig_full = f"{head.strip()} -> {ret_type}"
                    else:
                        sig_full = sig_raw
                elif "{" in sig_raw:
                    sig_full = sig_raw.split("{", 1)[0].strip()
                else:
                    sig_full = sig_raw
                # Strip leading `fn <name>` since the linked symbol name precedes it
                signature = re.sub(rf"^fn\s+{re.escape(name)}\s*", "", sig_full)
                # Find end of function declaration (closing brace or single-line `= expr;`)
                end_line = i + 1
                if "{" in lines[i] and "}" not in lines[i]:
                    depth = lines[i].count("{") - lines[i].count("}")
                    while depth > 0 and i + 1 < len(lines):
                        i += 1
                        depth += lines[i].count("{") - lines[i].count("}")
                    end_line = i + 1

            items.append(
                DocItem(
                    section=current_section,
                    kind=kind,
                    name=name,
                    signature=signature,
                    doc=" ".join(doc_lines).strip(),
                    start_line=start_line,
                    end_line=end_line,
                )
            )
            doc_lines.clear()
            i += 1
            continue

        if stripped:
            doc_lines.clear()
        i += 1

    return items


def render_markdown(items: list[DocItem], source_rel: str) -> str:
    sections: list[str] = []
    by_section: dict[str, list[DocItem]] = {}
    for item in items:
        if item.section not in by_section:
            sections.append(item.section)
            by_section[item.section] = []
        by_section[item.section].append(item)

    out: list[str] = [
        "<!-- Generated by scripts/gen_common_docs.py; do not edit manually. -->",
        "",
        "# Common `.ulam` Helpers",
        "",
        f"Defined in [`{source_rel}`](../{source_rel}) (`#!/usr/bin/env -S ulam common.ulam <script>.ulam`).",
        "",
        "*Human quick reference — for LLM/agent context, pass [`examples/common.ulam`](../examples/common.ulam) directly so the full implementations are available.*",
    ]

    for sec in sections:
        out.extend(["", f"## {sec}"])
        for item in by_section[sec]:
            line_ref = (
                f"L{item.start_line}"
                if item.start_line == item.end_line
                else f"L{item.start_line}-L{item.end_line}"
            )
            src_link = f"../{source_rel}#{line_ref}"
            sig = f"`{item.signature}`" if item.signature else ""
            sep = " " if item.kind in ("type", "let") else ""
            if item.doc:
                out.append(f"- [`{item.name}`]({src_link}){sep}{sig} — {item.doc}")
            else:
                out.append(f"- [`{item.name}`]({src_link}){sep}{sig}")

    out.append("")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("examples/common.ulam"),
        help="Input .ulam helper module (default: examples/common.ulam)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/common_helpers.md"),
        help="Output Markdown reference path (default: docs/common_helpers.md)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if the output file is missing or out of date",
    )
    args = parser.parse_args()

    source_text = args.input.read_text(encoding="utf-8")
    items = parse_ulam_docs(source_text)
    markdown = render_markdown(items, args.input.as_posix())
    if args.check:
        existing = args.output.read_text(encoding="utf-8") if args.output.exists() else ""
        if existing != markdown:
            raise SystemExit(
                f"{args.output} is out of date; run: python3 scripts/gen_common_docs.py"
            )
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")
    print(f"Wrote {len(items)} documented items to {args.output}")


if __name__ == "__main__":
    main()
