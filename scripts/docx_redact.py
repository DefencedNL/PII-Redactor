"""Extract text from a .docx and write redactions back into it, keeping formatting.

Text is built from every paragraph (body, tables, text boxes, headers, footers, footnotes,
endnotes, comments) joined with "\n". Each piece of text remembers which XML node it came
from, so a character span in that text can be mapped back to the exact runs to rewrite.
"""
import io
import re

from docx import Document
from docx.oxml import parse_xml
from lxml import etree
from docx.oxml.ns import qn

from .office_history import accept_revisions, scrub

W_P, W_T, W_TAB, W_BR, W_CR = qn("w:p"), qn("w:t"), qn("w:tab"), qn("w:br"), qn("w:cr")
MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"


def _paragraph_nodes(p):
    """Text-bearing nodes of one paragraph, in order, not descending into nested paragraphs."""
    out = []

    def walk(el):
        for child in el:
            tag = child.tag
            if tag == W_P or tag == MC_FALLBACK:
                continue  # nested paragraph (text box) is handled on its own; fallback duplicates content
            if tag == W_T:
                out.append((child, child.text or "", True))
            elif tag == W_TAB:
                out.append((child, "\t", False))
            elif tag in (W_BR, W_CR):
                out.append((child, "\n", False))
            else:
                walk(child)

    walk(p)
    return out


# every part besides the body that can hold text
EXTRA_PARTS = re.compile(r"/word/(header\d*|footer\d*|footnotes|endnotes|comments)\.xml")


def _extra_roots(doc):
    """[(part, xml root, needs_write_back)] for headers, footers, footnotes, endnotes and comments.

    Taken straight from the package, so headers no section points at are included too. python-docx
    parses some of these parts itself (edits are saved with it); footnotes/endnotes it only keeps as
    bytes, so those are parsed here and written back in _flush().
    """
    out = []
    for part in sorted(doc.part.package.iter_parts(), key=lambda p: str(p.partname)):
        if not EXTRA_PARTS.fullmatch(str(part.partname)):
            continue
        if getattr(part, "_element", None) is not None:
            out.append((part, part._element, False))
        else:
            out.append((part, parse_xml(part.blob), True))
    return out


def _paragraphs(roots):
    for root in roots:
        for p in root.iter(W_P):
            if any(a.tag == MC_FALLBACK for a in p.iterancestors()):
                continue
            yield p


class DocxText:
    def __init__(self, data: bytes):
        self.doc = Document(io.BytesIO(data))
        self.extra = _extra_roots(self.doc)
        # accept tracked changes first: deleted text would otherwise stay in the file, unseen by the model
        self.revisions = sum(accept_revisions(r) for r in [self.doc.element] + [r for _, r, _ in self.extra])
        self.segments = []  # (start, end, node, editable)
        parts, pos = [], 0
        roots = [self.doc.element.body] + [root for _, root, _ in self.extra]
        for i, p in enumerate(_paragraphs(roots)):
            if i:
                parts.append("\n")
                pos += 1
            for node, text, editable in _paragraph_nodes(p):
                self.segments.append((pos, pos + len(text), node, editable))
                parts.append(text)
                pos += len(text)
        self.text = "".join(parts)

    def apply(self, spans) -> bytes:
        """spans: dicts with start, end, placeholder (non-overlapping)."""
        edits = {}    # id(node) -> (node, [(local_start, local_end, replacement)])
        removals = []
        for s in spans:
            placed = False
            for seg_start, seg_end, node, editable in self.segments:
                if seg_end <= s["start"] or seg_start >= s["end"]:
                    continue
                a, b = max(s["start"], seg_start) - seg_start, min(s["end"], seg_end) - seg_start
                if not editable:
                    removals.append(node)
                    continue
                repl = "" if placed else s["placeholder"]
                placed = True
                edits.setdefault(id(node), (node, []))[1].append((a, b, repl))
        for node, changes in edits.values():
            t = node.text or ""
            for a, b, repl in sorted(changes, reverse=True):
                t = t[:a] + repl + t[b:]
            node.text = t
            node.set(XML_SPACE, "preserve")
        for node in removals:
            if node.getparent() is not None:
                node.getparent().remove(node)
        for part, root, write_back in self.extra:
            # comment authors / initials are personal data by definition
            if str(part.partname) == "/word/comments.xml":
                for c in root.iter(qn("w:comment")):
                    for attr in ("w:author", "w:initials"):
                        if c.get(qn(attr)) is not None:
                            c.set(qn(attr), "")
            # parts python-docx only holds as bytes (footnotes, endnotes): write the edited XML back
            if write_back:
                part._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
        out = io.BytesIO()
        self.doc.save(out)
        return scrub(out.getvalue())  # thumbnail, authors, editing ids, ...
