"""Extract Item 1 and Item 1A from common HTML filing layouts."""

import re
from lxml import html, etree

BLOCKS = set("p div li tr td th h1 h2 h3 h4 h5 h6 br hr section article center".split())
ITEM = re.compile(r"^item\s*(1[abc]?|2|7a?|8)\b[\s.\-–—:]*", re.I)
TITLES = {
    "1": r"business\b",
    "1a": r"risk\s+factors?\b",
    "1b": r"unresolved\s+staff",
    "1c": r"cybersecurity\b",
    "2": r"properties\b",
    "7": r"management",
    "7a": r"quantitative",
    "8": r"financial\s+statements",
}
SCOPES = {"risk": ("1a", {"1b", "1c", "2"}), "business": ("1", {"1a", "1b", "2"})}


def blocks(raw):
    doc = html.fromstring(raw, parser=html.HTMLParser(encoding="utf-8", recover=True))
    for node in doc.xpath(
        "//*[local-name()='script' or local-name()='style' or local-name()='head' or contains(name(),':hidden') or contains(name(),':header')]"
    ):
        node.drop_tree()
    parts, lines = [], []

    def flush():
        line = " ".join(
            "".join(parts).replace("\u00ad", "").replace("\u200b", "").split()
        )
        if line:
            lines.append(line)
        parts.clear()

    for event, elem in etree.iterwalk(doc, events=("start", "end")):
        if not isinstance(elem.tag, str):
            continue
        if elem.tag.lower() in BLOCKS:
            flush()
        if event == "start" and elem.text:
            parts.append(elem.text)
        if event == "end" and elem.tail:
            parts.append(elem.tail)
    flush()
    return lines


def section(lines, scope="risk"):
    start_key, stops = SCOPES[scope]
    headings = []
    for i, line in enumerate(lines):
        match = ITEM.match(line)
        if not match or len(line) > 200:
            continue
        key = match[1].lower()
        title = line[match.end() :].strip()
        if not title and i + 1 < len(lines):
            title = lines[i + 1]
        if re.match(TITLES[key], title, re.I):
            headings.append((i, key))
    candidates = []
    for i, key in headings:
        if key != start_key:
            continue
        end = next(
            (j for j, later in headings if j > i and later in stops | {start_key}), None
        )
        if end is None:
            continue
        # Discard running headers, page numbers and most standalone subheadings.
        passages = [
            s
            for s in lines[i + 1 : end]
            if len(s.split()) >= 16
            and len(s) >= 85
            and sum(c.isalpha() for c in s) / len(s) > 0.53
        ]
        if len(passages) >= 3:
            candidates.append(passages)
    # Some filers place the formal item numbers in a back-of-book cross-reference.
    # Use a stand-alone heading followed by prose and a recognizable next section.
    if not candidates and scope == "risk":
        boundaries = {
            "non-gaap financial measures",
            "sales and marketing",
            "properties",
            "cybersecurity",
            "information about our executive officers",
            "quantitative and qualitative disclosures about market risk",
        }
        secondary = []
        for i, line in enumerate(lines[:-1]):
            if i and ITEM.fullmatch(lines[i - 1]):
                continue
            following = lines[i + 1 : i + 3]
            if (
                line.casefold() != "risk factors"
                or following[0].isdigit()
                or not any(len(v.split()) >= 8 for v in following)
            ):
                continue
            end = next(
                (
                    j
                    for j in range(i + 1, len(lines))
                    if lines[j].casefold() in boundaries
                ),
                None,
            )
            if end is None or any(i < j < end and k in stops for j, k in headings):
                continue
            passages = [
                s
                for s in lines[i + 1 : end]
                if len(s.split()) >= 16
                and len(s) >= 85
                and sum(c.isalpha() for c in s) / len(s) > 0.53
            ]
            if len(passages) >= 3:
                bucket = candidates if len(following[0].split()) >= 8 else secondary
                bucket.append(passages)
        if not candidates:
            candidates = secondary
    return max(candidates, key=lambda p: sum(map(len, p)), default=[])
