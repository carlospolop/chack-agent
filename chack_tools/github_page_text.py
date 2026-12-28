"""Conservative GitHub main-content view; unknown layouts keep the whole page."""
from __future__ import annotations

from html.parser import HTMLParser
import re
from urllib.parse import urlsplit

_CLOSING = {tag: re.compile(r"</" + tag + r"\s*>", re.I) for tag in ("head", "main", "title")}


class _Boundaries(HTMLParser):
    def __init__(self, source: str):
        super().__init__(convert_charrefs=False)
        self.source = source
        self.position_line = 1
        self.position_start = 0
        self.opens = {"head": [], "main": [], "title": []}
        self.closes = {"head": [], "main": [], "title": []}
        self.in_head = False
        self.malformed = False

    def _absolute_offset(self):
        row, column = self.getpos()
        while self.position_line < row:
            index = self.source.find("\n", self.position_start)
            if index < 0:
                raise ValueError("Invalid HTML parser position")
            self.position_start = index + 1
            self.position_line += 1
        return self.position_start + column

    def handle_starttag(self, tag, attrs):
        if tag == "head":
            self.in_head = True
        if tag in self.opens and (tag != "title" or self.in_head):
            self.opens[tag].append((self._absolute_offset(), attrs))

    def handle_startendtag(self, tag, attrs):
        if tag in {"main", "head"} or (tag == "title" and self.in_head):
            self.malformed = True

    def handle_endtag(self, tag):
        if tag == "head":
            self.in_head = False
        if tag in self.closes and (tag != "title" or self.in_head):
            start = self._absolute_offset()
            closing = _CLOSING[tag].match(self.source, start)
            self.closes[tag].append((start, closing.end() if closing else start))


def github_main_html(raw: str, source_url: str) -> str:
    """Keep the exact HEAD title and entire single main, or return ``raw`` unchanged."""
    try:
        parsed = urlsplit(source_url)
        if (parsed.scheme != "https" or parsed.hostname != "github.com" or parsed.port not in (None, 443)
                or parsed.username is not None or parsed.password is not None):
            return raw
        boundaries = _Boundaries(raw)
        boundaries.feed(raw)
        boundaries.close()
        if boundaries.malformed or any(len(boundaries.opens[tag]) != 1 or len(boundaries.closes[tag]) != 1
                                       for tag in ("head", "main", "title")):
            return raw
        head_start, _ = boundaries.opens["head"][0]
        head_end_start, head_end = boundaries.closes["head"][0]
        start, attrs = boundaries.opens["main"][0]
        identifiers = [value for name, value in attrs if name == "id"]
        title_start, _ = boundaries.opens["title"][0]
        end_start, end = boundaries.closes["main"][0]
        title_end_start, title_end = boundaries.closes["title"][0]
        if (identifiers not in ([], ["start-of-content"], ["js-repo-pjax-container"])
                or not (head_start < title_start < title_end_start < title_end <= head_end_start
                        < head_end <= start < end_start < end)):
            return raw
        return raw[title_start:title_end] + "\n" + raw[start:end]
    except (ValueError, IndexError, TypeError):
        return raw
