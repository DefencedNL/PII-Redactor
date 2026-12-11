"""Strip editing history and identifying metadata from Word (.docx) and Excel (.xlsx/.xlsm) files.

accept_revisions(root)  accepts Word tracked changes on a parsed XML part: deleted text is
                        removed (otherwise it survives redaction, unseen, in <w:delText>),
                        insertions are kept as plain text, formatting-change records dropped.
scrub(data)             runs on the finished file (zip bytes) and removes:
  - the page thumbnail (a picture of the unredacted first page)
  - author, last-modified-by, revision number, last-printed date (core properties)
  - company, manager, total editing time (app properties)
  - Word: editing-session ids (rsid) and the reviewer list (people.xml)
  - Excel: the shared-workbook revision log (old cell values + user names), the folder the
    file was last saved in (often contains a user name), the "reserved by" user
Custom document properties (sensitivity labels, document-management ids) are left alone.
"""
import io
import posixpath
import re
import zipfile

from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
w = lambda tag: f"{{{W}}}{tag}"

# revision bookkeeping that is simply dropped when changes are accepted
_DROP = ["rPrChange", "pPrChange", "sectPrChange", "tblPrChange", "tblPrExChange", "trPrChange",
         "tcPrChange", "tblGridChange", "numberingChange", "cellIns", "cellDel", "cellMerge",
         "moveFromRangeStart", "moveFromRangeEnd", "moveToRangeStart", "moveToRangeEnd",
         "customXmlInsRangeStart", "customXmlInsRangeEnd", "customXmlDelRangeStart", "customXmlDelRangeEnd",
         "customXmlMoveFromRangeStart", "customXmlMoveFromRangeEnd", "customXmlMoveToRangeStart", "customXmlMoveToRangeEnd"]
_MARKER_PARENTS = {w("rPr"), w("trPr")}  # <w:ins/>/<w:del/> here only mark a paragraph mark or table row


def _attached(el, root):
    return el is root or any(a is root for a in el.iterancestors())


def accept_revisions(root) -> int:
    """Accept all tracked changes in one Word XML part, in place. Returns how many were found."""
    count = 0
    # a table row marked deleted goes entirely
    for mark in list(root.iter(w("del"))):
        if mark.getparent() is not None and mark.getparent().tag == w("trPr"):
            row = mark.getparent().getparent()
            if row is not None and row.getparent() is not None:
                row.getparent().remove(row)
                count += 1
    for tag in ("del", "moveFrom"):
        for el in list(root.iter(w(tag))):
            if not _attached(el, root):
                continue
            el.getparent().remove(el)
            count += 1
    for tag in ("ins", "moveTo"):
        for el in list(root.iter(w(tag))):
            if not _attached(el, root):
                continue
            parent = el.getparent()
            count += 1
            if parent.tag in _MARKER_PARENTS:
                parent.remove(el)
                continue
            i = parent.index(el)
            for child in list(el):
                parent.insert(i, child)
                i += 1
            parent.remove(el)
    for tag in _DROP:
        for el in list(root.iter(w(tag))):
            if _attached(el, root):
                el.getparent().remove(el)
                count += 1 if tag.endswith("Change") else 0
    return count


def _xml(data):
    return etree.fromstring(data)


def _dump(root):
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def _rels_name(part):
    d, f = posixpath.split(part)
    return posixpath.join(d, "_rels", f + ".rels")


def scrub(data: bytes) -> bytes:
    zin = zipfile.ZipFile(io.BytesIO(data))
    names = zin.namelist()
    parts = {}  # name -> new bytes
    drop = set()
    get = lambda n: parts[n] if n in parts else zin.read(n)

    # --- parts to remove entirely: thumbnail, Excel revision log -------------------------------
    for rels_name in [n for n in names if n.endswith(".rels")]:
        rels = _xml(get(rels_name))
        base = posixpath.dirname(posixpath.dirname(rels_name))  # folder of the part owning these rels
        changed = False
        for rel in list(rels):
            rtype, target = rel.get("Type", ""), rel.get("Target", "")
            if rel.get("TargetMode") == "External":
                continue
            path = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join(base, target))
            if rtype.endswith("/thumbnail") or path.startswith("xl/revisions/"):
                rels.remove(rel)
                drop.add(path)
                changed = True
        if changed:
            parts[rels_name] = _dump(rels)
    drop |= {n for n in names if n.startswith("xl/revisions/")}
    drop |= {_rels_name(n) for n in drop}
    if "[Content_Types].xml" in names:
        ct = _xml(get("[Content_Types].xml"))
        for o in list(ct.iter(f"{{{CT_NS}}}Override")):
            if o.get("PartName", "").lstrip("/") in drop:
                ct.remove(o)
        parts["[Content_Types].xml"] = _dump(ct)

    # --- document properties -------------------------------------------------------------------
    if "docProps/core.xml" in names:
        core = _xml(get("docProps/core.xml"))
        for el in list(core):
            name = etree.QName(el).localname
            if name in ("creator", "lastModifiedBy"):
                el.text = ""
            elif name == "revision":
                el.text = "1"
            elif name == "lastPrinted":
                core.remove(el)
        parts["docProps/core.xml"] = _dump(core)
    if "docProps/app.xml" in names:
        app = _xml(get("docProps/app.xml"))
        for el in app:
            name = etree.QName(el).localname
            if name in ("Company", "Manager"):
                el.text = ""
            elif name == "TotalTime":
                el.text = "0"
        parts["docProps/app.xml"] = _dump(app)

    # --- Word: editing-session ids, reviewer list ----------------------------------------------
    for n in names:
        if not (n.startswith("word/") and n.endswith(".xml")) or n in drop:
            continue
        root = _xml(get(n))
        touched = False
        for el in root.iter():
            for attr in [a for a in el.attrib if a.startswith(f"{{{W}}}rsid")]:
                del el.attrib[attr]
                touched = True
        for el in list(root.iter(w("rsids"), w("rsid"))):  # settings list + per-style ids
            if _attached(el, root):
                el.getparent().remove(el)
                touched = True
        if n == "word/people.xml":  # names/accounts of everyone who commented or tracked changes
            for el in root.iter():
                for attr in list(el.attrib):
                    if etree.QName(attr).localname in ("author", "userId", "providerId"):
                        el.set(attr, "")
                        touched = True
        if touched:
            parts[n] = _dump(root)

    # --- Excel: folder the file was saved in, "reserved by" user -------------------------------
    if "xl/workbook.xml" in names:
        wb = _xml(get("xl/workbook.xml"))
        for el in list(wb.iter()):
            if not isinstance(el.tag, str):
                continue
            name = etree.QName(el).localname
            if name == "absPath":
                holder = el
                # usually wrapped in <mc:AlternateContent><mc:Choice>...</mc:Choice></mc:AlternateContent>
                while holder.getparent() is not None and holder.getparent().tag.startswith(f"{{{MC_NS}}}") \
                        and len(holder.getparent()) == 1:
                    holder = holder.getparent()
                if holder.getparent() is not None:
                    holder.getparent().remove(holder)
            elif name == "fileSharing" and el.get("userName") is not None:
                el.set("userName", "")
        parts["xl/workbook.xml"] = _dump(wb)

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for info in zin.infolist():
            if info.filename in drop:
                continue
            zf.writestr(info, get(info.filename), compress_type=zipfile.ZIP_DEFLATED)
    return out.getvalue()
