#!/usr/bin/env python3
"""Where the main text of the paper is hard to read: long sentences and long paragraphs.

The main text runs from the introduction to the conclusion. Supplement blocks,
tables, figures and displayed equations are left out; an item of a list counts
as a paragraph. The script reports, per section, the words, the mean length of
a sentence and how many sentences and paragraphs are above the limits, and
then lists the longest ones with their line in main.tex.

    python readability_report.py            # the report
    python readability_report.py --check    # fail above the hard limits
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "main.tex"
FIRST, LAST = r"\section{Introduction}", r"\section*{Availability and reproducibility}"
SKIPPED = ("supplement", "table", "table*", "figure", "figure*", "equation", "equation*", "align", "align*")
LONG_SENTENCE, LONG_PARAGRAPH = 40, 200          # reported
HARD_SENTENCE, HARD_PARAGRAPH = 60, 260          # --check fails above these


def main_text(lines: list[str]) -> list[tuple[int, str]]:
    """The lines of the main text with their numbers; skipped environments become empty lines."""
    start = next(i for i, line in enumerate(lines) if line.startswith(FIRST))
    stop = next(i for i, line in enumerate(lines) if line.startswith(LAST))
    kept, inside = [], None
    for number in range(start, stop):
        line = re.sub(r"(?<!\\)%.*", "", lines[number])
        if inside is None:
            opened = re.match(r"\s*\\begin\{([a-z*]+)\}", line)
            if opened and opened.group(1) in SKIPPED:
                inside, line = opened.group(1), ""
        elif re.match(r"\s*\\end\{" + re.escape(inside) + r"\}", line):
            inside, line = None, ""
        else:
            line = ""
        kept.append((number + 1, line))
    return kept


def plain(text: str) -> str:
    """LaTeX markup taken out, so that words can be counted."""
    text = re.sub(r"\$[^$]*\$", " X ", text)
    text = re.sub(r"\\(?:ref|cite|label|pageref)\{[^}]*\}", " X ", text)
    text = re.sub(r"\\(?:emph|textbf|texttt|textit|inbrief|finding|paragraph|subsection|section)\*?\{", " ", text)
    text = re.sub(r"\\(?:begin|end)\{[a-z*]+\}(?:\[[^\]]*\])?", " ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?|\\.", " ", text)
    text = text.replace("~", " ").replace("{", " ").replace("}", " ")
    return re.sub(r"\s+", " ", text).strip()


def paragraphs(kept: list[tuple[int, str]]) -> list[tuple[str, int, str]]:
    """(section, first line, plain text) of every paragraph and list item."""
    out, section, first, buffer = [], "", 0, []

    def close() -> None:
        nonlocal buffer
        text = plain(" ".join(buffer))
        if len(text.split()) > 3:
            out.append((section, first, text))
        buffer = []

    for number, line in kept:
        heading = re.match(r"\\section\{(.*)\}", line)
        breaks = (not line.strip() or heading
                  or re.match(r"\s*\\(item|paragraph|subsection|inbrief|finding)\b", line)
                  or re.match(r"\s*\\(begin|end)\{(itemize|enumerate|description)\}", line))
        if breaks:
            close()
            if heading:
                section = plain(heading.group(1))
                continue
        if line.strip():
            if not buffer:
                first = number
            buffer.append(line)
    close()
    return out


def sentences(text: str) -> list[str]:
    return [part for part in re.split(r"(?<=[.!?])[)']*\s+(?=[A-Z(])", text) if len(part.split()) > 1]


def main() -> int:
    check = "--check" in sys.argv[1:]
    items = paragraphs(main_text(PAPER.read_text(encoding="utf-8").splitlines()))
    by_section: dict[str, list[tuple[int, str]]] = {}
    for section, first, text in items:
        by_section.setdefault(section, []).append((first, text))
    all_sentences = [(first, s) for _, first, text in items for s in sentences(text)]
    print(f"{'section':42s} {'words':>6s} {'sent.':>6s} {'mean':>5s} {'>' + str(LONG_SENTENCE):>5s} "
          f"{'par.':>5s} {'>' + str(LONG_PARAGRAPH):>5s}")
    for section, rows in by_section.items():
        found = [s for _, text in rows for s in sentences(text)]
        words = sum(len(text.split()) for _, text in rows)
        mean = sum(len(s.split()) for s in found) / max(len(found), 1)
        print(f"{section[:42]:42s} {words:6d} {len(found):6d} {mean:5.1f} "
              f"{sum(len(s.split()) > LONG_SENTENCE for s in found):5d} {len(rows):5d} "
              f"{sum(len(text.split()) > LONG_PARAGRAPH for _, text in rows):5d}")
    total = sum(len(text.split()) for _, _, text in items)
    lengths = [len(s.split()) for _, s in all_sentences]
    print(f"{'all':42s} {total:6d} {len(lengths):6d} {sum(lengths) / len(lengths):5.1f} "
          f"{sum(n > LONG_SENTENCE for n in lengths):5d} {len(items):5d} "
          f"{sum(len(text.split()) > LONG_PARAGRAPH for _, _, text in items):5d}")
    print("\nlongest sentences (line of the paragraph, words):")
    for first, sentence in sorted(all_sentences, key=lambda item: -len(item[1].split()))[:15]:
        print(f"  {first:5d} {len(sentence.split()):4d}  {sentence[:96]}")
    print("\nlongest paragraphs and list items (line, words):")
    for _, first, text in sorted(items, key=lambda item: -len(item[2].split()))[:12]:
        print(f"  {first:5d} {len(text.split()):4d}  {text[:96]}")
    worst_sentence = max(lengths)
    worst_paragraph = max(len(text.split()) for _, _, text in items)
    if check:
        ok = worst_sentence <= HARD_SENTENCE and worst_paragraph <= HARD_PARAGRAPH
        print(f"\nlongest sentence {worst_sentence} words (limit {HARD_SENTENCE}), longest paragraph "
              f"{worst_paragraph} words (limit {HARD_PARAGRAPH}): {'within the limits' if ok else 'ABOVE A LIMIT'}")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
