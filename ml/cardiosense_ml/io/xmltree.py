"""Parse an untrusted XML upload into a small tree that holds only what the ECG readers use.

Two jobs, both done while the parser runs:

* Safety. No entity is ever defined or fetched (defusedxml refuses them), and the number of elements, their depth and
  the size of any single tag or comment are capped, so a few kilobytes cannot become gigabytes. A plain
  `<!DOCTYPE RestingECG SYSTEM "restecg.dtd">`, which every GE MUSE export carries, is accepted: nothing is fetched.
* Privacy. Names, identifiers, addresses, free-text comments and diagnoses are dropped here: element text is kept only
  for the tags in KEEP_TEXT and attributes only for the names in KEEP_ATTRS, so they never reach the readers, an error
  message or a log. A birth date is kept only long enough to work out an age.
"""
from __future__ import annotations

import re
from xml.etree.ElementTree import Element, TreeBuilder

from .ecg import ECGInputError

MAX_XML_BYTES = 25 * 1024 * 1024
MAX_ELEMENTS = 200_000     # a 12-lead aECG with every wave of every beat annotated has a few thousand
MAX_DEPTH = 60             # the deepest format (HL7 aECG) nests about 20 levels
MAX_TOKEN_BYTES = 1 << 20  # one tag, comment or DOCTYPE; sample data is text and is not limited by this
_CHUNK = 1 << 16

# Tag names are unique enough across the three formats to share one list (lower case, without namespace).
KEEP_TEXT = frozenset("""
    waveformtype samplebase sampleexponent leadbytecounttotal leadsamplecounttotal leadtimeoffset
    leadoffsetfirstsample leadamplitudeunitsperbit leadamplitudeunits leadid leadsamplesize leadoff leaddatacrc32
    waveformdata patientage ageunits dateofbirth acquisitiondate gender
    documenttype documentversion samplingrate signalresolution resolution acquisitiontype bitspersample signalsigned
    numberchannelsallocated parsedwaveforms years months weeks days hours sex
    digits
""".split())
KEEP_ATTRS = frozenset("""
    code value unit
    dataencoding compression compressmethod compressflag numberofleads leadlabels durationperchannel samplespersecond
    resolution signalsigned bitspersample nbitspersample date
""".split())

_NATIVE = {"utf-8", "utf8", "us-ascii", "ascii", "iso-8859-1", "latin-1", "latin1"}
_MULTIBYTE = {"gb2312", "gbk", "gb18030", "big5", "shift_jis", "shift-jis", "windows-31j", "euc-jp", "euc-kr"}


def looks_like_xml(data: bytes) -> bool:
    """True if the first character is '<' (after a byte order mark and white space)."""
    head = data[:512]
    if head[:2] in (b"\xff\xfe", b"\xfe\xff"):
        head = head[2:]
    elif head[:3] == b"\xef\xbb\xbf":
        head = head[3:]
    return head.replace(b"\x00", b"").lstrip()[:1] == b"<"


def _tidy_encoding(data: bytes) -> tuple[bytes, str | None]:
    """(bytes, encoding to force). Everything the readers use is ASCII, so a file whose stated encoding is wrong
    (re-saved UTF-16 files, accented names in a file that says UTF-8) is still read; a truly broken one is not."""
    if b"\x00" in data[:200]:
        return data, None  # UTF-16: the parser finds the byte order itself
    m = re.match(rb"""\s*(?:\xef\xbb\xbf)?\s*<\?xml[^>]{0,200}?encoding\s*=\s*["']([A-Za-z0-9._-]{1,40})["']""", data)
    stated = m.group(1).decode("ascii").lower() if m else "utf-8"
    if stated in _MULTIBYTE:  # the parser knows only single-byte encodings
        return data.decode(stated.replace("windows-31j", "cp932"), "replace").encode("utf-8"), "utf-8"
    if stated.startswith("utf-16") or stated in _NATIVE:
        if stated in ("iso-8859-1", "latin-1", "latin1"):
            return data, None
        try:
            data.decode("utf-8")
            return data, "utf-8"
        except UnicodeDecodeError:
            return data, "iso-8859-1"
    return data, None


class _Builder(TreeBuilder):
    def __init__(self):
        super().__init__()
        self.count, self.stack = 0, []

    def start(self, tag, attrs):
        self.count += 1
        if self.count > MAX_ELEMENTS:
            raise ECGInputError("The XML file has far more elements than an ECG file should.")
        if len(self.stack) >= MAX_DEPTH:
            raise ECGInputError("The XML file is nested far deeper than an ECG file should be.")
        name = _local(tag).lower()
        self.stack.append(name in KEEP_TEXT)
        return super().start(name, {k: v for k, v in ((_local(a).lower(), v) for a, v in attrs.items())
                                    if k in KEEP_ATTRS})

    def data(self, text):
        if self.stack and self.stack[-1]:
            super().data(text)

    def end(self, tag):
        self.stack.pop()
        return super().end(_local(tag).lower())


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse(data: bytes) -> Element:
    """The document's root element, with lower-case local names. Raises ECGInputError for anything unsafe or broken."""
    from defusedxml.common import DefusedXmlException
    from defusedxml.ElementTree import DefusedXMLParser, ParseError

    if len(data) > MAX_XML_BYTES:
        raise ECGInputError(f"The XML file is larger than {MAX_XML_BYTES // (1024 * 1024)} MB.")
    data, encoding = _tidy_encoding(data)
    parser = DefusedXMLParser(target=_Builder(), encoding=encoding, forbid_dtd=False, forbid_entities=True,
                              forbid_external=True)
    try:
        for i in range(0, len(data), _CHUNK):
            parser.feed(data[i:i + _CHUNK])
            # bytes the parser holds without having finished a token: a huge tag, comment or attribute list
            if min(i + _CHUNK, len(data)) - max(parser.parser.CurrentByteIndex, 0) > MAX_TOKEN_BYTES:
                raise ECGInputError("The XML file has a single tag far larger than an ECG file should.")
        return parser.close()
    except DefusedXmlException:
        raise ECGInputError("The XML file defines entities or refers to other files, which is not accepted. "
                            "Export the ECG again without them.") from None
    except ParseError as e:
        line = getattr(e, "position", (0, 0))[0]
        raise ECGInputError(f"The XML file is damaged or cut short (near line {line}).") from None
    except (ValueError, LookupError, AssertionError) as e:
        if isinstance(e, ECGInputError):
            raise
        raise ECGInputError("The XML file could not be read (its text encoding is not supported).") from None
