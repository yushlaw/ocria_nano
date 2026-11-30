"""Synthesise the sample documents used by ``ocria_nano_demo.ipynb``.

Everything here is drawn with Pillow from text written for this demo, then
pushed through a scanner / phone-camera simulation. Because we render the
pages ourselves we know exactly what they say, so the notebook can score OCR
output against ground truth instead of eyeballing it.

    python make_samples.py          # writes ./samples/

Needs Pillow and NumPy. The Hebrew and Arabic lines of the multilingual page
also need ``python-bidi`` and ``arabic-reshaper``; without them, or without a
font for a script, that line is skipped.

Outputs
    invoice.png        ruled table + totals          (table -> DataFrame demo)
    report.png         headings, lists, table        (layout -> Markdown demo)
    polyglot.png       one sentence per language     (script-routing demo)
    receipt.jpg        phone photo of a till receipt
    prose.png          clean single-column text      (stress-test base image)
    scanned_8p.pdf     8 image-only pages            (throughput demo)
    mixed.pdf          2 born-digital + 2 scanned    (OCR-routing demo)
    truth.json         ground truth for all of the above
"""
from __future__ import annotations

import io
import json
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent / "samples"
DPI = 200                       # every page image is A4 at 200 dpi
A4 = (1654, 2339)
INK = (28, 28, 32)
PAPER = (251, 248, 240)

# ----------------------------------------------------------------------------
# fonts
# ----------------------------------------------------------------------------
FONTS = {
    "serif":      ["times.ttf", "Times New Roman.ttf", "LiberationSerif-Regular.ttf", "DejaVuSerif.ttf"],
    "serif-bold": ["timesbd.ttf", "Times New Roman Bold.ttf", "LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf"],
    "sans":       ["arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf"],
    "sans-bold":  ["arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "georgia":    ["georgia.ttf", "Georgia.ttf", "DejaVuSerif.ttf"],
    "calibri":    ["calibri.ttf", "Helvetica.ttc", "DejaVuSans.ttf"],
    "verdana":    ["verdana.ttf", "Verdana.ttf", "DejaVuSans.ttf"],
    "mono":       ["consola.ttf", "Menlo.ttc", "LiberationMono-Regular.ttf", "DejaVuSansMono.ttf"],
    "mono-bold":  ["consolab.ttf", "Menlo.ttc", "LiberationMono-Bold.ttf", "DejaVuSansMono-Bold.ttf"],
    "zh":         ["msyh.ttc", "PingFang.ttc", "NotoSansCJK-Regular.ttc", "simsun.ttc"],
    "ja":         ["YuGothM.ttc", "msgothic.ttc", "Hiragino Sans GB.ttc", "NotoSansCJK-Regular.ttc"],
    "ko":         ["malgun.ttf", "AppleSDGothicNeo.ttc", "NotoSansCJK-Regular.ttc"],
    "caucasus":   ["sylfaen.ttf", "DejaVuSans.ttf"],
    "thai":       ["LeelawUI.ttf", "tahoma.ttf", "Thonburi.ttc"],
}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    """First available face for ``kind``; falls back to matplotlib's bundled DejaVu."""
    for name in FONTS[kind]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        import matplotlib
        ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        for name in FONTS[kind]:
            if (ttf / name).exists():
                return ImageFont.truetype(str(ttf / name), size)
    except ImportError:
        pass
    raise OSError(f"no font available for {kind!r}")


def pt(points: float) -> int:
    """Typographic points -> pixels at the page DPI."""
    return round(points * DPI / 72)


# ----------------------------------------------------------------------------
# a tiny page-layout engine that remembers what it drew
# ----------------------------------------------------------------------------
class Page:
    def __init__(self, size=A4, margin=170, bg="white"):
        self.img = Image.new("RGB", size, bg)
        self.d = ImageDraw.Draw(self.img)
        self.w, self.h = size
        self.m = margin
        self.y = margin
        self.lines: list[dict] = []          # ground truth, reading order

    # -- primitives ---------------------------------------------------------
    def put(self, s, f, x=None, y=None, fill=INK, record=True, anchor="la", truth=None):
        """Draw one line of text; return its pixel bbox."""
        x = self.m if x is None else x
        y = self.y if y is None else y
        self.d.text((x, y), s, font=f, fill=fill, anchor=anchor)
        box = self.d.textbbox((x, y), s, font=f, anchor=anchor)
        if record:
            self.lines.append({"text": truth if truth is not None else s, "bbox": list(box)})
        return box

    def wrap(self, s, f, width):
        words, out, cur = s.split(), [], ""
        for w in words:
            trial = f"{cur} {w}".strip()
            if f.getlength(trial) <= width or not cur:
                cur = trial
            else:
                out.append(cur)
                cur = w
        if cur:
            out.append(cur)
        return out

    def para(self, s, f, x=None, width=None, leading=1.38, after=0.7, fill=INK):
        x = self.m if x is None else x
        width = (self.w - self.m - x) if width is None else width
        step = round(f.size * leading)
        for ln in self.wrap(s, f, width):
            self.put(ln, f, x=x, fill=fill)
            self.y += step
        self.y += round(f.size * after)

    def space(self, px):
        self.y += px

    def rule(self, x0=None, x1=None, width=2, fill=INK):
        x0 = self.m if x0 is None else x0
        x1 = self.w - self.m if x1 is None else x1
        self.d.line([(x0, self.y), (x1, self.y)], fill=fill, width=width)

    def table(self, header, rows, widths, f, fb, align=None, row_h=None, ruled=True,
              header_fill=(232, 236, 242), x=None):
        """Draw a table; cells are recorded row by row. Returns its pixel bbox."""
        x0 = self.m if x is None else x
        row_h = row_h or round(f.size * 2.1)
        align = align or ["l"] * len(widths)
        y0 = self.y
        total = sum(widths)
        if header_fill:
            self.d.rectangle([x0, y0, x0 + total, y0 + row_h], fill=header_fill)
        for r, row in enumerate([header] + rows):
            cx = x0
            fr = fb if r == 0 else f
            for cell, w, a in zip(row, widths, align):
                ty = self.y + row_h // 2
                if a == "r":
                    self.put(cell, fr, x=cx + w - 18, y=ty, anchor="rm")
                elif a == "c":
                    self.put(cell, fr, x=cx + w // 2, y=ty, anchor="mm")
                else:
                    self.put(cell, fr, x=cx + 18, y=ty, anchor="lm")
                cx += w
            self.y += row_h
        y1 = self.y
        if ruled:
            for r in range(len(rows) + 2):
                yy = y0 + r * row_h
                self.d.line([(x0, yy), (x0 + total, yy)], fill=INK, width=3 if r in (0, 1, len(rows) + 1) else 1)
            cx = x0
            for w in widths + [0]:
                self.d.line([(cx, y0), (cx, y1)], fill=INK, width=1)
                cx += w
        else:
            self.d.line([(x0, y0 + row_h), (x0 + total, y0 + row_h)], fill=INK, width=3)
        return [x0, y0, x0 + total, y1]

    @property
    def text(self) -> str:
        return "\n".join(l["text"] for l in self.lines)


# ----------------------------------------------------------------------------
# degradations: what a scanner, a fax machine or a phone does to a page
# ----------------------------------------------------------------------------
def scan_effect(img, seed=0, skew=0.5, blur=0.7, noise=7.0, jpeg=62, tint=PAPER, shadow=0.0):
    """A plausible flatbed scan: paper tint, slight skew, soft focus, sensor noise, JPEG."""
    rng = np.random.default_rng(seed)
    a = np.asarray(img.convert("RGB"), dtype=np.float32) * (np.array(tint, np.float32) / 255.0)
    if shadow:
        h, w = a.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        a *= (1.0 - shadow * (0.65 * xx / w + 0.35 * yy / h))[..., None]
    im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    if skew:
        im = im.rotate(skew, resample=Image.BICUBIC, fillcolor=tuple(int(v) for v in np.asarray(im)[5, 5]))
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    if noise:
        a = np.asarray(im, dtype=np.float32)
        a = a + rng.normal(0.0, noise, a.shape[:2]).astype(np.float32)[..., None]
        im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    if jpeg:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=jpeg)
        im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return im


#: stress-test axes -> five severity levels each (level 0 is the untouched page)
DEGRADATIONS = {
    "blur":   {"label": "Out of focus",       "unit": "Gaussian blur radius (px)", "levels": [0, 1.5, 2.5, 3.5, 4.5]},
    "noise":  {"label": "Sensor noise",       "unit": "noise sigma (0-255)",        "levels": [0, 30, 60, 90, 120]},
    "jpeg":   {"label": "JPEG compression",   "unit": "JPEG quality",               "levels": [100, 20, 10, 5, 2]},
    "lowres": {"label": "Low resolution",     "unit": "effective scan DPI",         "levels": [200, 110, 75, 55, 45]},
    "fade":   {"label": "Faded ink",          "unit": "ink contrast (%)",           "levels": [100, 40, 20, 10, 5]},
    "skew":   {"label": "Skewed page",        "unit": "rotation (degrees)",         "levels": [0, 2, 5, 10, 15]},
}


def degrade(img, kind: str, level: int, seed: int = 7):
    """Apply one degradation at severity ``level`` (0-4). Returns a new RGB image."""
    v = DEGRADATIONS[kind]["levels"][level]
    im = img.convert("RGB")
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(v)) if v else im
    if kind == "noise":
        if not v:
            return im
        rng = np.random.default_rng(seed)
        a = np.asarray(im, dtype=np.float32)
        a = a + rng.normal(0.0, v, a.shape[:2]).astype(np.float32)[..., None]
        return Image.fromarray(a.clip(0, 255).astype(np.uint8))
    if kind == "jpeg":
        if v >= 100:
            return im
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=v)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if kind == "lowres":
        if v >= DPI:
            return im
        small = im.resize((round(im.width * v / DPI), round(im.height * v / DPI)), Image.BILINEAR)
        return small.resize(im.size, Image.BICUBIC)
    if kind == "fade":
        a = np.asarray(im, dtype=np.float32)
        return Image.fromarray((255 - (255 - a) * (v / 100.0)).clip(0, 255).astype(np.uint8))
    if kind == "skew":
        return im.rotate(v, resample=Image.BICUBIC, fillcolor=(255, 255, 255)) if v else im
    raise ValueError(kind)


def phone_photo(img, seed=3):
    """Lay a document on a desk and photograph it slightly off-axis in poor light."""
    rng = np.random.default_rng(seed)
    pad = 110
    W, H = img.width + 2 * pad, img.height + 2 * pad
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    desk = np.stack([92 + 10 * np.sin(xx / 37.0), 70 + 8 * np.sin(xx / 37.0), 52 + 6 * np.sin(xx / 37.0)], -1)
    canvas = Image.fromarray(desk.clip(0, 255).astype(np.uint8))
    paper = img.convert("RGBA").rotate(-2.4, resample=Image.BICUBIC, expand=True)
    canvas.paste(paper, ((W - paper.width) // 2, (H - paper.height) // 2), paper)
    # mild keystone: the top edge is further from the lens than the bottom
    k = 0.045
    src = [k * W, 0, 0, H, W, H, (1 - k) * W, 0]
    canvas = canvas.transform((W, H), Image.QUAD, src, resample=Image.BICUBIC)
    a = np.asarray(canvas, dtype=np.float32)
    light = 1.06 - 0.42 * ((xx / W) * 0.55 + (yy / H) * 0.45)       # light falls off to the bottom right
    a = a * light[..., None] * np.array([1.0, 0.985, 0.93], np.float32)
    a = a + rng.normal(0.0, 5.0, a.shape[:2]).astype(np.float32)[..., None]
    im = Image.fromarray(a.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=70)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


# ----------------------------------------------------------------------------
# sample 1: invoice
# ----------------------------------------------------------------------------
INVOICE_ITEMS = [
    ("1", "Borosilicate beaker set, 5 pieces",      12,  38.50),
    ("2", "Digital pipette, 100-1000 uL",            4, 219.00),
    ("3", "Nitrile gloves, box of 200 (size M)",    30,  14.95),
    ("4", "pH buffer solution kit",                  6,  27.40),
    ("5", "Centrifuge tubes 15 mL, pack of 500",     8,  64.25),
    ("6", "On-site calibration service",             1, 350.00),
]
SHIPPING, TAX_RATE = 45.00, 0.0825


def make_invoice():
    p = Page()
    f, fb = font("sans", pt(10.5)), font("sans-bold", pt(10.5))
    small = font("sans", pt(9))
    p.put("Brightwater Lab Supply Co.", font("sans-bold", pt(19)))
    p.put("INVOICE", font("sans-bold", pt(24)), x=p.w - p.m, anchor="ra")
    p.space(pt(30))
    for ln in ["48 Foundry Lane, Unit 6", "Eastmere, EM4 7QT", "accounts@brightwater-lab.example"]:
        p.put(ln, small)
        p.space(pt(13))
    meta_y = p.m + pt(34)
    for k, v in [("Invoice no.", "BW-2025-00417"), ("Issue date", "14 March 2025"), ("Due date", "13 April 2025")]:
        p.put(f"{k}: {v}", f, x=p.w - p.m, y=meta_y, anchor="ra")
        meta_y += pt(15)
    p.space(pt(26))
    top = p.y
    p.put("Bill to", fb)
    p.space(pt(16))
    for ln in ["Dr. Helena Voss", "Institute for Freshwater Research", "210 Mill Race Road", "Thornbury, TB2 9LA"]:
        p.put(ln, f)
        p.space(pt(14.5))
    bottom = p.y
    p.y = top
    x2 = p.w // 2 + 60
    p.put("Ship to", fb, x=x2)
    p.space(pt(16))
    for ln in ["Receiving Dock B", "Institute for Freshwater Research", "Lakeside Campus, Gate 3", "Thornbury, TB2 9LC"]:
        p.put(ln, f, x=x2)
        p.space(pt(14.5))
    p.y = bottom + pt(22)

    rows, subtotal = [], 0.0
    for no, desc, qty, unit in INVOICE_ITEMS:
        amount = round(qty * unit, 2)
        subtotal += amount
        rows.append([no, desc, str(qty), f"{unit:,.2f}", f"{amount:,.2f}"])
    widths = [90, 664, 130, 210, 220]
    p.table(["No.", "Description", "Qty", "Unit price", "Amount"], rows, widths, f, fb,
            align=["c", "l", "r", "r", "r"], row_h=pt(26))
    tax = round(subtotal * TAX_RATE, 2)
    total = round(subtotal + SHIPPING + tax, 2)
    p.space(pt(16))
    xr, xl = p.w - p.m - 18, p.w - p.m - 430
    for k, v, bold in [("Subtotal", subtotal, False), ("Shipping", SHIPPING, False),
                       (f"Tax ({TAX_RATE * 100:.2f}%)", tax, False), ("Total due", total, True)]:
        ff = fb if bold else f
        if bold:
            p.d.line([(xl, p.y - 8), (p.w - p.m, p.y - 8)], fill=INK, width=3)
        y = p.y
        p.put(k, ff, x=xl, y=y)
        p.put(f"{v:,.2f}", ff, x=xr, y=y, anchor="ra")
        p.space(pt(19))
    p.space(pt(36))
    p.put("Payment terms", fb)
    p.space(pt(16))
    p.para("Payment is due within 30 days of the issue date. Please quote the invoice number on your "
           "remittance. Goods remain the property of Brightwater Lab Supply Co. until paid in full.", small)
    p.y = p.h - p.m
    p.put("Thank you for your order.", font("serif", pt(11)), x=p.w // 2, anchor="ma")
    truth = {
        "items": [{"no": int(n), "description": d, "qty": q, "unit_price": u, "amount": round(q * u, 2)}
                  for n, d, q, u in INVOICE_ITEMS],
        "subtotal": round(subtotal, 2), "shipping": SHIPPING, "tax": tax, "total": total,
    }
    return scan_effect(p.img, seed=11, skew=0.45, blur=0.7, noise=6), p, truth


# ----------------------------------------------------------------------------
# sample 2: structured report page
# ----------------------------------------------------------------------------
REPORT_TABLE = [
    ["Upper Tarn",   "2,310", "9.4",  "8.1", "99.2%"],
    ["Mirror Lake",  "2,145", "11.2", "7.9", "98.8%"],
    ["Glacier Pond", "2,480", "6.7",  "9.3", "97.5%"],
    ["Lower Tarn",   "1,890", "13.6", "6.8", "98.9%"],
    ["Cedar Basin",  "1,720", "14.9", "7.6", "99.4%"],
]


def make_report():
    p = Page()
    body, bold = font("serif", pt(11)), font("serif-bold", pt(11))
    h2 = font("sans-bold", pt(17))
    hdr = font("sans", pt(8.5))
    p.put("Brightwater Environmental Trust", hdr, y=p.m - pt(34), fill=(90, 90, 96))
    p.put("Report No. 2025-14", hdr, x=p.w - p.m, y=p.m - pt(34), anchor="ra", fill=(90, 90, 96))
    p.put("Alpine Lake Monitoring Program", font("sans-bold", pt(22)))
    p.space(pt(32))
    p.put("Annual Field Report, Season 2025", font("serif", pt(13)), fill=(60, 60, 66))
    p.space(pt(34))

    p.put("Summary", h2)
    p.space(pt(24))
    p.para("Between May and October the field team serviced 14 monitoring stations across three "
           "catchments. Water temperature, dissolved oxygen and turbidity were logged every 15 minutes, "
           "producing 1.24 million readings with 98.6% uptime. Surface temperatures peaked at 17.8 degrees "
           "on 9 August, two days earlier than in 2024.", body)

    p.put("Key findings", h2)
    p.space(pt(24))
    for b in ["Ice-off occurred 11 days earlier than the ten-year average.",
              "Dissolved oxygen stayed above 7.5 mg/L at every station except Lower Tarn.",
              "Turbidity spikes followed each storm that brought more than 30 mm of rain.",
              "Battery failures dropped from 9 incidents to 2 after the solar retrofit."]:
        p.d.ellipse([p.m + 22, p.y + 14, p.m + 32, p.y + 24], fill=INK)
        p.para(b, body, x=p.m + 56, after=0.25)
    p.space(pt(10))

    p.put("Station overview", h2)
    p.space(pt(26))
    p.table(["Station", "Elevation (m)", "Mean temp (C)", "Min DO (mg/L)", "Uptime"], REPORT_TABLE,
            [330, 250, 260, 260, 214], body, bold, align=["l", "r", "r", "r", "r"], row_h=pt(22), ruled=False)
    p.space(pt(26))

    p.put("Next steps", h2)
    p.space(pt(24))
    for i, b in enumerate(["Replace the two remaining lead-acid batteries before the first snowfall.",
                           "Add a conductivity probe at Lower Tarn to trace the oxygen deficit.",
                           "Publish the cleaned dataset under an open licence by 31 January."], 1):
        y = p.y
        p.put(f"{i}.", body, x=p.m + 18, y=y)
        p.lines.pop()                                   # merge the marker into the item's first line
        n0 = len(p.lines)
        p.para(b, body, x=p.m + 56, after=0.25)
        p.lines[n0]["text"] = f"{i}. " + p.lines[n0]["text"]
    p.put("Page 3 of 12", hdr, x=p.w // 2, y=p.h - p.m + pt(20), anchor="ma", fill=(90, 90, 96))
    return scan_effect(p.img, seed=5, skew=-0.35, blur=0.65, noise=6), p


# ----------------------------------------------------------------------------
# sample 3: one sentence per language
# ----------------------------------------------------------------------------
POLYGLOT = [
    # language, script, font kind, sentence, right-to-left?
    ("English",    "Latin",      "serif",    "The archive holds 4,812 letters written between 1890 and 1914.", False),
    ("French",     "Latin",      "serif",    "Où est la bibliothèque ? Elle est fermée le dimanche, hélas.", False),
    ("German",     "Latin",      "serif",    "Die Straßenbahn fährt über die Brücke zum alten Schloss.", False),
    ("Spanish",    "Latin",      "serif",    "¿Cuánto cuesta el billete de tren a Málaga mañana?", False),
    ("Polish",     "Latin",      "serif",    "W Szczebrzeszynie chrząszcz brzmi w trzcinie, a żółw śpi.", False),
    ("Turkish",    "Latin",      "serif",    "Şu köşedeki çiçekçi dükkânı öğleden sonra açılıyor.", False),
    ("Vietnamese", "Latin",      "serif",    "Tôi muốn một tách cà phê sữa đá, cảm ơn bạn rất nhiều.", False),
    ("Russian",    "Cyrillic",   "serif",    "Съешь же ещё этих мягких французских булок да выпей чаю.", False),
    ("Ukrainian",  "Cyrillic",   "serif",    "Жебракують філософи при ґанку церкви в Гадячі.", False),
    ("Greek",      "Greek",      "serif",    "Η βιβλιοθήκη ανοίγει στις εννέα το πρωί κάθε Δευτέρα.", False),
    ("Chinese",    "Han",        "zh",       "今天的天气很好，我们一起去公园散步吧。", False),
    ("Japanese",   "Kana + Han", "ja",       "吾輩は猫である。名前はまだ無い。", False),
    ("Korean",     "Hangul",     "ko",       "오늘 날씨가 참 좋네요. 같이 산책하러 갈까요?", False),
    ("Hebrew",     "Hebrew",     "sans",     "הספרייה נפתחת בשעה תשע בבוקר בכל יום שני", True),
    ("Arabic",     "Arabic",     "sans",     "تفتح المكتبة أبوابها في الساعة التاسعة صباحا", True),
    ("Armenian",   "Armenian",   "caucasus", "Գրադարանը բացվում է առավոտյան ժամը իննին։", False),
    ("Georgian",   "Georgian",   "caucasus", "ბიბლიოთეკა იხსნება დილის ცხრა საათზე.", False),
    ("Thai",       "Thai",       "thai",     "ห้องสมุดเปิดเก้าโมงเช้าทุกวันจันทร์", False),
]


def _visual(text: str, lang: str) -> str:
    """Logical -> visual order for right-to-left scripts (Pillow's basic layout is LTR only)."""
    from bidi.algorithm import get_display
    if lang == "Arabic":
        import arabic_reshaper
        text = arabic_reshaper.reshape(text)
    return get_display(text)


def make_polyglot():
    p = Page(margin=190)
    p.put("One page, eighteen languages", font("sans-bold", pt(20)))
    p.space(pt(40))
    size = pt(14)
    entries = []
    for lang, script, kind, sentence, rtl in POLYGLOT:
        try:
            f = font(kind, size)
            drawn = _visual(sentence, lang) if rtl else sentence
        except (OSError, ImportError):
            continue                                     # font or shaping helper missing: skip the line
        box = p.put(drawn, f, truth=sentence)
        entries.append({"language": lang, "script": script, "text": sentence, "bbox": list(box)})
        p.space(pt(31))
    return scan_effect(p.img, seed=21, skew=0.0, blur=0.6, noise=5, jpeg=75), p, entries


# ----------------------------------------------------------------------------
# sample 4: till receipt, photographed
# ----------------------------------------------------------------------------
RECEIPT = [
    ("c", "HARBOUR STREET MARKET", True), ("c", "12 Quay Road, Port Ellery", False), ("c", "Tel. 555-0142", False),
    ("-", "", False),
    ("lr", ("Date: 14/03/2025", "Time: 18:42"), False), ("lr", ("Cashier: 07", "Till: 3"), False),
    ("-", "", False),
    ("lr", ("Sourdough loaf", "4.20"), False), ("lr", ("Oat milk 1L x2", "5.98"), False),
    ("lr", ("Free-range eggs (12)", "3.75"), False), ("lr", ("Cherry tomatoes 500g", "2.49"), False),
    ("lr", ("Olive oil 750ml", "8.90"), False), ("lr", ("Dark chocolate 70%", "2.35"), False),
    ("lr", ("Ground coffee 250g", "6.40"), False),
    ("-", "", False),
    ("lr", ("SUBTOTAL", "34.07"), False), ("lr", ("VAT 5%", "1.70"), False), ("lr", ("TOTAL", "35.77"), True),
    ("lr", ("CARD ****4821", "35.77"), False),
    ("-", "", False),
    ("c", "Thank you for shopping local!", False),
]


def make_receipt():
    p = Page(size=(700, 1330), margin=56, bg=(250, 249, 244))
    f, fb = font("mono", 30), font("mono-bold", 34)
    for kind, val, bold in RECEIPT:
        ff = fb if bold else f
        if kind == "-":
            p.space(10)
            p.d.line([(p.m, p.y), (p.w - p.m, p.y)], fill=(120, 120, 120), width=2)
            p.space(26)
            continue
        if kind == "c":
            p.put(val, ff, x=p.w // 2, anchor="ma")
        else:
            y = p.y
            p.put(val[0], ff, x=p.m, y=y)
            p.lines.pop()
            p.put(val[1], ff, x=p.w - p.m, y=y, anchor="ra", truth=f"{val[0]} {val[1]}")
        p.space(50 if bold else 46)
    p.img = p.img.crop((0, 0, p.w, p.y + 30))            # tear the receipt off below the last line
    return phone_photo(p.img), p


# ----------------------------------------------------------------------------
# samples 5-7: prose pages, an 8-page scanned PDF and a mixed PDF
# ----------------------------------------------------------------------------
CORPUS = [
    ("Harbour log", "The survey vessel left harbour at 05:40 under a low overcast, carrying 14 crew and 2,300 litres of fresh water. By noon the wind had backed to the north-west and the swell rose to nearly three metres. The captain reduced speed to 6 knots and ordered every hatch secured before the first sounding line was lowered."),
    ("Port records", "Records from the old customs house show that 418 ships cleared the port in 1887, almost double the figure for 1879. Timber, salt fish and wool made up most of the outbound cargo, while coal and machine parts dominated imports. A single clerk, paid 62 pounds a year, copied every manifest by hand."),
    ("Calibration procedure", "To calibrate the instrument, place the reference block on the stage and close the shutter. Wait 90 seconds for the lamp to stabilise, then record five readings at intervals of 10 seconds. If the spread exceeds 0.4%, clean the lens with a dry cloth and repeat the procedure from the beginning."),
    ("Orchard notes", "The orchard covers 37 hectares on a south-facing slope, planted mostly with late-ripening apples. Frost in April destroyed roughly a fifth of the blossom, yet the harvest still reached 1,150 tonnes. Growers credit the new wind machines, which raised night temperatures by up to 2.5 degrees during the coldest hours."),
    ("Library minutes", "Members voted 27 to 9 in favour of extending the library's opening hours. From 1 March the reading room will stay open until 21:00 on weekdays and until 17:30 on Saturdays. The additional staffing cost, estimated at 18,400 per year, will be met from the existing reserve fund."),
    ("Sensor network", "Each sensor node draws about 38 milliwatts when transmitting and less than 1 milliwatt when asleep. With a 6,000 mAh battery and a reporting interval of 15 minutes, the expected service life is close to four years. Nodes installed above 2,000 metres should be fitted with the insulated enclosure."),
    ("Bridge works", "The bridge was closed for 11 weeks while engineers replaced 64 corroded hangers and resurfaced the deck. Traffic was diverted along the river road, adding an average of 23 minutes to each crossing. Although the work finished 9 days late, the final cost came in 3% under the approved budget."),
    ("Rainfall summary", "Rainfall for the quarter totalled 412 millimetres, well above the long-term mean of 305. The wettest day was 17 November, when 58 millimetres fell in under six hours and the lower meadow flooded. Reservoir storage ended the period at 91% of capacity, its highest level since 2019."),
    ("Admissions notice", "Applicants must submit two references, a certified copy of their diploma and a statement of no more than 800 words. Incomplete files will not be reviewed. Interviews are scheduled for the week of 12 May, and successful candidates will be notified in writing within 10 working days."),
    ("Printing works", "The printing press at Marlow Lane ran continuously from 1902 until 1968, producing an estimated 40 million pages. Its last foreman kept a notebook listing every breakdown, 1,206 in all, together with the cause and the time lost. Historians now regard the notebook as a unique record of industrial maintenance."),
    ("Exercise trial", "During the trial, 240 volunteers were divided into three groups of equal size. The first group walked 30 minutes a day, the second cycled for 20 minutes, and the third made no change to their routine. After 12 weeks, resting heart rate had fallen by 6.1 and 4.8 beats per minute in the two active groups."),
    ("Museum acquisition", "The museum acquired the collection in 1954 for the sum of 7,500 dollars. It comprises 312 glass negatives, 45 albumen prints and a leather-bound ledger describing each exposure. Conservation work began last spring; so far 128 plates have been cleaned, scanned at 1,200 dpi and rehoused in acid-free sleeves."),
]
PAGE_FONTS = [("serif", "serif-bold"), ("sans", "sans-bold"), ("georgia", "serif-bold"),
              ("calibri", "sans-bold"), ("verdana", "sans-bold")]


def prose_page(i: int, n_paras: int = 6, size_pt: float = 11.0):
    """Page ``i`` of an endless supply of distinct single-column pages."""
    body_kind, head_kind = PAGE_FONTS[i % len(PAGE_FONTS)]
    if body_kind == "verdana":
        size_pt -= 1.0                                  # Verdana runs wide
    p = Page()
    body, head = font(body_kind, pt(size_pt)), font(head_kind, pt(size_pt + 3))
    for k in range(n_paras):
        title, text = CORPUS[(i * 5 + k * 7) % len(CORPUS)]
        p.put(f"{i * n_paras + k + 1}. {title}", head)
        p.space(pt(size_pt + 3) + pt(8))
        p.para(text, body, after=1.1)
    p.put(f"- {i + 1} -", font(body_kind, pt(9)), x=p.w // 2, y=p.h - p.m + pt(16), anchor="ma")
    return p


def write_pdf(path, pages):
    """Minimal PDF writer. ``pages`` is a list of PIL images (embedded as full-page JPEGs,
    i.e. a scan with no text layer) or lists of strings (real, selectable Helvetica text)."""
    objs: list[bytes] = []

    def add(body: bytes) -> int:
        objs.append(body)
        return len(objs)

    def stream(dic: str, data: bytes) -> bytes:
        return f"<< {dic} /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"

    catalog, pages_obj = add(b""), add(b"")
    helv = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    helv_b = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    W, H = A4[0] * 72 / DPI, A4[1] * 72 / DPI
    kids = []
    for pg in pages:
        if isinstance(pg, Image.Image):
            buf = io.BytesIO()
            pg.convert("L").save(buf, "JPEG", quality=58)
            img = add(stream(f"/Type /XObject /Subtype /Image /Width {pg.width} /Height {pg.height} "
                             f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode", buf.getvalue()))
            content = add(stream("", f"q {W:.2f} 0 0 {H:.2f} 0 0 cm /Im0 Do Q".encode()))
            res = f"<< /XObject << /Im0 {img} 0 R >> >>"
        else:
            ops, y = ["BT"], H - 72
            for ln in pg:
                bold = ln.startswith("# ")
                ln = ln[2:] if bold else ln
                esc = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                size = 14 if bold else 10.5
                ops.append(f"/F{2 if bold else 1} {size} Tf 1 0 0 1 72 {y:.1f} Tm ({esc}) Tj")
                y -= 24 if bold else 15
            ops.append("ET")
            data = zlib.compress("\n".join(ops).encode("cp1252"))
            content = add(stream("/Filter /FlateDecode", data))
            res = f"<< /Font << /F1 {helv} 0 R /F2 {helv_b} 0 R >> >>"
        kids.append(add(f"<< /Type /Page /Parent {pages_obj} 0 R /MediaBox [0 0 {W:.2f} {H:.2f}] "
                        f"/Resources {res} /Contents {content} 0 R >>".encode()))
    objs[catalog - 1] = f"<< /Type /Catalog /Pages {pages_obj} 0 R >>".encode()
    objs[pages_obj - 1] = (f"<< /Type /Pages /Count {len(kids)} /Kids [" +
                           " ".join(f"{k} 0 R" for k in kids) + "] >>").encode()
    out, offsets = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode() + b"0000000000 65535 f \n"
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root {catalog} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    Path(path).write_bytes(bytes(out))


def digital_page_lines(i: int, n_paras: int = 6, width: int = 92):
    """Text for a born-digital page: same corpus, wrapped to ~92 characters."""
    import textwrap
    lines = []
    for k in range(n_paras):
        title, text = CORPUS[(i * 5 + k * 7 + 3) % len(CORPUS)]
        lines.append(f"# {title}")
        lines += textwrap.wrap(text, width)
        lines.append("")
    return lines


# ----------------------------------------------------------------------------
def build(out: Path = OUT, verbose: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    truth: dict = {"dpi": DPI}

    img, page, inv = make_invoice()
    img.save(out / "invoice.png", dpi=(DPI, DPI))
    truth["invoice"] = {"text": page.text, **inv}

    img, page = make_report()
    img.save(out / "report.png", dpi=(DPI, DPI))
    truth["report"] = {"text": page.text, "table": REPORT_TABLE}

    img, page, entries = make_polyglot()
    img.save(out / "polyglot.png", dpi=(DPI, DPI))
    truth["polyglot"] = {"text": page.text, "lines": entries}

    img, page = make_receipt()
    img.save(out / "receipt.jpg", quality=88, dpi=(DPI, DPI))
    truth["receipt"] = {"text": page.text}

    page = prose_page(0)
    page.img.save(out / "prose.png", dpi=(DPI, DPI))
    truth["prose"] = {"text": page.text}

    scans, texts = [], []
    for i in range(8):
        pg = prose_page(i + 1)
        scans.append(scan_effect(pg.img, seed=100 + i, skew=[0.4, -0.3, 0.6, -0.5][i % 4], blur=0.7, noise=6, jpeg=0))
        texts.append(pg.text)
    write_pdf(out / "scanned_8p.pdf", scans)
    truth["scanned_8p"] = {"pages": texts}

    mixed = [digital_page_lines(0), scans[0], digital_page_lines(1), scans[1]]
    write_pdf(out / "mixed.pdf", mixed)
    truth["mixed"] = {"kinds": ["digital", "scanned", "digital", "scanned"]}

    (out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
    if verbose:
        for f in sorted(out.iterdir()):
            print(f"{f.name:18s} {f.stat().st_size / 1024:8.0f} kB")
    return truth


if __name__ == "__main__":
    build()
