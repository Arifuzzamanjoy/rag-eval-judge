"""Synthetic messy documents with ground truth: clinic referrals, RFQs and insurance claims.

Every value comes from Faker or a fixed vocabulary. No real personal data is used. NPI-like IDs
start with 9 (real NPIs start with 1 or 2) but keep a valid NPI check digit, so a checksum can
catch misreads the way it would on real forms.

Pipeline per document:

1. make a record (the ground truth),
2. render it to a vector PDF with one of several layouts, printed or handwriting-style fonts,
   some fields left blank, distractor numbers (phone, fax header, stamps),
3. rasterise and degrade it with Augraphy at one of three levels: clean / office scan / bad
   fax (noise, blur, skew, low DPI, fax halftone, bleed, folds),
4. save an image-only PDF plus a JSONL line with the values and metadata.

Duplicates are planted on purpose: exact re-sends (byte-identical files) and near-duplicates
(the same record re-scanned at another level, or the same person / RFQ with a typo).
Everything is seed-fixed, so `ragjudge gen-data` reproduces the same files.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import random
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np

from .schemas import CLAIM_TYPES, UNITS, URGENCY

log = logging.getLogger(__name__)

LEVELS = ("clean", "office", "fax")

# Open-licence fonts from github.com/google/fonts, pinned by hash. Fetched, not committed.
FONTS = {
    "caveat": (
        "ofl/caveat/Caveat%5Bwght%5D.ttf",
        "0bdb6b660482d31531b3945849fba5916b3ef8695da7024a9e6b9ee3c4157988",
    ),
    "homemade": (
        "apache/homemadeapple/HomemadeApple-Regular.ttf",
        "dd1baaca3cde1b1f8415aed3b0aea6808655c9d9ca5a99c7282d9accc16c1a58",
    ),
    "indie": (
        "ofl/indieflower/IndieFlower-Regular.ttf",
        "ccc94b22b156e9c5dfe50fd051f01b097600b252c24473e624bb43a143140a94",
    ),
    "kalam": (
        "ofl/kalam/Kalam-Regular.ttf",
        "57cecb63d4608019371954274ae1d8c397764debd5b19d4a33c1efa4dc923c0b",
    ),
    "reenie": (
        "ofl/reeniebeanie/ReenieBeanie.ttf",
        "0ea608aa325bf9e11c9590cc0b63dcf7cd215e270784f1ebbe6fad4927b31ff8",
    ),
    "shadows": (
        "ofl/shadowsintolight/ShadowsIntoLight.ttf",
        "1347863151acdc00fa281daaba1a3543dbce5870b55f9cf7479a15bb84007681",
    ),
    "elite": (
        "apache/specialelite/SpecialElite-Regular.ttf",
        "a776fcb4ceb8bdf03e2967688ebdad42680de5b91a7e62c17e718ae212d14bc4",
    ),
}
HAND_FONTS = ("caveat", "homemade", "indie", "kalam", "reenie", "shadows")
PRINT_FONTS = ("helv", "tiro", "cour", "elite")  # base-14 Helvetica / Times / Courier + typewriter


def fetch_fonts(dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for name, (path, sha) in FONTS.items():
        f = dest / f"{name}.ttf"
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != sha:
            r = httpx.get(
                f"https://github.com/google/fonts/raw/main/{path}",
                follow_redirects=True,
                timeout=60,
            )
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != sha:
                raise RuntimeError(f"font {name}: checksum mismatch, refusing to use it")
            f.write_bytes(r.content)
        out.append(f)
    return out


# ------------------------------------------------------------------ vocabularies
ICD = [
    ("M54.50", "Low back pain, unspecified"),
    ("E11.9", "Type 2 diabetes mellitus without complications"),
    ("I10", "Essential (primary) hypertension"),
    ("J45.909", "Unspecified asthma, uncomplicated"),
    ("K21.9", "Gastro-esophageal reflux disease without esophagitis"),
    ("M17.11", "Unilateral primary osteoarthritis, right knee"),
    ("G43.909", "Migraine, unspecified, not intractable"),
    ("F41.1", "Generalized anxiety disorder"),
    ("N18.30", "Chronic kidney disease, stage 3 unspecified"),
    ("H40.9", "Unspecified glaucoma"),
    ("L40.0", "Psoriasis vulgaris"),
    ("R07.9", "Chest pain, unspecified"),
    ("M25.511", "Pain in right shoulder"),
    ("E78.5", "Hyperlipidemia, unspecified"),
    ("R51.9", "Headache, unspecified"),
    ("G47.33", "Obstructive sleep apnea"),
    ("I48.91", "Unspecified atrial fibrillation"),
    ("K58.9", "Irritable bowel syndrome without diarrhea"),
    ("J30.9", "Allergic rhinitis, unspecified"),
    ("R10.9", "Unspecified abdominal pain"),
]
PLAN_SUFFIX = (
    "Health Plan",
    "Mutual Health",
    "Care Alliance",
    "Benefit Trust",
    "HealthCare",
    "Medical Group",
)
PARTS = [
    "Hex bolt M8 x 40 zinc",
    "Nitrile gloves size L",
    "Stainless washer M10",
    "Copper pipe 15mm",
    "Ball bearing 6204-2RS",
    "Cable tie 300mm black",
    "Safety goggles clear",
    "PVC elbow 90 deg 32mm",
    "Hydraulic hose 1/2in",
    "LED panel 600x600",
    "Thermal paste 5g",
    "Fuse 10A slow blow",
    "Printer toner black",
    "Shipping carton 18x12x10",
    "Industrial adhesive 300ml",
    "O-ring kit metric",
    "Drill bit set HSS",
    "Torque wrench 1/2in",
    "Packing tape 48mm",
    "Filter cartridge 10in",
    "Circuit breaker 20A",
    "Steel angle 40x40x4",
    "Air filter F7",
    "Lubricant spray 400ml",
    "Hand sanitizer 1L",
    "Surgical masks box",
    "Gate valve 2in brass",
    "Ethernet cable Cat6 2m",
    "Label roll 100x150",
    "Pallet wrap 500mm",
]
LABELS = {
    "patient_name": ["Patient Name", "Patient", "Name of Patient", "Pt. Name"],
    "dob": ["Date of Birth", "DOB", "D.O.B.", "Birth Date"],
    "referring_provider": [
        "Referring Provider",
        "Referring Physician",
        "Referred By",
        "Ordering Provider",
    ],
    "npi": ["NPI", "Provider NPI", "NPI #", "NPI No."],
    "diagnosis_code": ["Diagnosis Code", "ICD-10", "Dx Code", "ICD-10 Code"],
    "diagnosis_text": [
        "Diagnosis",
        "Diagnosis Description",
        "Reason for Referral",
        "Dx Description",
    ],
    "insurer": ["Insurance", "Insurer", "Health Plan", "Insurance Carrier"],
    "member_id": ["Member ID", "Member #", "Subscriber ID", "Member No."],
    "referral_date": ["Referral Date", "Date of Referral", "Date Referred", "Date"],
    "urgency": ["Urgency", "Priority", "Urgency Level", "Priority Level"],
    "rfq_number": ["RFQ Number", "RFQ No.", "RFQ #", "Quote Request No."],
    "supplier": ["Supplier", "Vendor", "To (Supplier)", "Vendor Name"],
    "date": ["Date", "RFQ Date", "Date Issued", "Issue Date"],
    "delivery_date": ["Delivery Date", "Required By", "Need By Date", "Requested Delivery"],
    "policy_number": ["Policy Number", "Policy No.", "Policy #", "Policy ID"],
    "claimant": ["Claimant", "Claimant Name", "Insured Name", "Name of Claimant"],
    "incident_date": ["Date of Incident", "Incident Date", "Date of Loss", "Loss Date"],
    "amount": ["Amount Claimed", "Claim Amount", "Total Amount", "Estimated Loss"],
    "claim_type": ["Claim Type", "Type of Claim", "Loss Type", "Nature of Claim"],
}
TITLES = {
    "clinic_referral": [
        "PATIENT REFERRAL FORM",
        "Referral Request",
        "Specialist Referral",
        "OUTPATIENT REFERRAL",
    ],
    "rfq": ["REQUEST FOR QUOTATION", "Request for Quote", "PURCHASE REQUEST / RFQ", "RFQ"],
    "insurance_claim": [
        "INSURANCE CLAIM FORM",
        "Claim Form",
        "NOTICE OF LOSS / CLAIM",
        "First Notice of Loss",
    ],
}
ITEM_HEADERS = {
    "part_no": ["Part No.", "Part Number", "Item #", "P/N"],
    "description": ["Description", "Item Description", "Description", "Details"],
    "qty": ["Qty", "Quantity", "Qty", "QTY"],
    "unit": ["Unit", "UOM", "Unit", "U/M"],
}
DATE_FORMATS = ("%m/%d/%Y", "%Y-%m-%d", "%d %b %Y", "%B %d, %Y", "%m-%d-%Y")
OPTIONAL = {
    "clinic_referral": ("member_id", "urgency", "diagnosis_text", "npi"),
    "rfq": ("delivery_date",),
    "insurance_claim": ("claim_type",),
}


def npi_check_digit(first9: str) -> str:
    """NPI check digit: Luhn over the 9 digits with the '80840' prefix."""
    digits = [int(c) for c in "80840" + first9]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def npi_valid(npi: str) -> bool:
    return len(npi) == 10 and npi.isdigit() and npi_check_digit(npi[:9]) == npi[9]


# ----------------------------------------------------------------------- records
@dataclass
class Style:
    layout: str
    print_font: str
    hand_font: str | None  # None = typed values
    date_fmt: str
    title: str
    labels: dict[str, str]
    blanks: tuple[str, ...]
    level: str
    extra_page: bool
    stamp: bool
    fax_header: bool
    checkbox_urgency: bool
    seed: int


def _fmt_date(d: date, fmt: str) -> str:
    return d.strftime(fmt)


def make_record(doc_type: str, rng: random.Random, fake) -> dict:
    """Ground-truth values (ISO dates, canonical strings) for one document."""
    today = date(2026, 1, 1) + timedelta(days=rng.randint(0, 330))
    if doc_type == "clinic_referral":
        code, text = rng.choice(ICD)
        first9 = "9" + "".join(rng.choice("0123456789") for _ in range(8))
        return {
            "patient_name": f"{fake.first_name()} {fake.last_name()}",
            "dob": (date(1940, 1, 1) + timedelta(days=rng.randint(0, 29000))).isoformat(),
            "referring_provider": f"Dr. {fake.first_name()} {fake.last_name()}",
            "npi": first9 + npi_check_digit(first9),
            "diagnosis_code": code,
            "diagnosis_text": text,
            "insurer": f"{fake.last_name()} {rng.choice(PLAN_SUFFIX)}",
            "member_id": "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(3))
            + "".join(rng.choice("0123456789") for _ in range(9)),
            "referral_date": today.isoformat(),
            "urgency": rng.choices(URGENCY, weights=(6, 3, 1))[0],
        }
    if doc_type == "rfq":
        items = []
        for _ in range(rng.randint(1, 6)):
            items.append(
                {
                    "part_no": f"{rng.choice(['PN', 'HX', 'ST', 'EL', 'MR'])}-"
                    + str(rng.randint(1000, 99999))
                    + (f"-{rng.choice('ABCDE')}" if rng.random() < 0.5 else ""),
                    "description": rng.choice(PARTS),
                    "qty": rng.choice(
                        [1, 2, 4, 5, 10, 12, 20, 24, 25, 50, 100, 150, 200, 250, 500]
                    ),
                    "unit": rng.choice(UNITS),
                }
            )
        num = rng.choice(
            [
                f"RFQ-{today.year}-{rng.randint(1000, 999999):06d}",
                f"RFQ{rng.randint(100000, 999999)}",
                f"Q-{rng.randint(10000, 99999)}",
            ]
        )
        return {
            "rfq_number": num,
            "supplier": fake.company(),
            "date": today.isoformat(),
            "line_items": items,
            "delivery_date": (today + timedelta(days=rng.randint(7, 90))).isoformat(),
        }
    if doc_type == "insurance_claim":
        pol = rng.choice(
            [
                f"POL-{rng.randint(10, 99)}-{rng.randint(1000000, 9999999)}",
                f"HO-{rng.randint(10000000, 99999999)}",
                f"AU{rng.randint(100000000, 999999999)}",
            ]
        )
        cents = rng.choice([0, 0, rng.randint(1, 99)])
        amt = f"{rng.randint(150, 48000)}.{cents:02d}"
        return {
            "policy_number": pol,
            "claimant": f"{fake.first_name()} {fake.last_name()}",
            "incident_date": (today - timedelta(days=rng.randint(1, 60))).isoformat(),
            "amount": amt,
            "claim_type": rng.choice(CLAIM_TYPES),
        }
    raise ValueError(doc_type)


def make_style(doc_type: str, rng: random.Random, level: str, seed: int) -> Style:
    layouts = ["boxed", "colon", "table"] + (["letter"] if doc_type != "rfq" else [])
    layout = rng.choice(layouts)
    hand = rng.choice(HAND_FONTS) if layout != "letter" and rng.random() < 0.45 else None
    optional = OPTIONAL[doc_type]
    blanks = tuple(f for f in optional if rng.random() < 0.15)
    return Style(
        layout=layout,
        print_font=rng.choice(PRINT_FONTS),
        hand_font=hand,
        date_fmt=rng.choice(DATE_FORMATS),
        title=rng.choice(TITLES[doc_type]),
        labels={k: rng.choice(v) for k, v in LABELS.items()},
        blanks=blanks,
        level=level,
        extra_page=rng.random() < 0.25,
        stamp=rng.random() < 0.5,
        fax_header=level == "fax" or rng.random() < 0.3,
        checkbox_urgency=layout == "boxed" and rng.random() < 0.5,
        seed=seed,
    )


def printed_values(
    doc_type: str, rec: dict, st: Style, rng: random.Random
) -> dict[str, str | None]:
    """How each field appears on the page (the 'printed' surface string)."""
    out: dict[str, str | None] = {}
    for k, v in rec.items():
        if k == "line_items":
            continue
        if k in st.blanks or v is None:
            out[k] = None
        elif k in ("dob", "referral_date", "date", "delivery_date", "incident_date"):
            out[k] = _fmt_date(date.fromisoformat(v), st.date_fmt)
        elif k == "amount":
            whole, cents = v.split(".")
            pretty = f"{int(whole):,}.{cents}"
            out[k] = rng.choice([f"${pretty}", f"USD {pretty}", pretty, f"${pretty}"])
        elif k == "member_id" and rng.random() < 0.3:
            out[k] = f"{v[:3]}-{v[3:6]}-{v[6:9]}-{v[9:]}"
        else:
            out[k] = str(v)
    return out


def ground_truth(doc_type: str, rec: dict, st: Style, printed: dict) -> dict:
    """Ground truth = the values a perfect reader would extract from this page."""
    gt = {}
    for k, v in rec.items():
        if k == "line_items":
            gt[k] = [dict(it) for it in v]
        else:
            gt[k] = None if printed.get(k) is None else v
    return gt


# ---------------------------------------------------------------------- render
W, H = 612, 792  # US Letter, points


class _Writer:
    def __init__(self, page, st: Style, fonts_dir: Path, rng: random.Random):
        self.page, self.st, self.rng = page, st, rng
        self.pfont = st.print_font
        if st.print_font == "elite":
            page.insert_font(fontname="elite", fontfile=str(fonts_dir / "elite.ttf"))
        if st.hand_font:
            page.insert_font(fontname="hand", fontfile=str(fonts_dir / f"{st.hand_font}.ttf"))

    def text(self, x, y, s, size=10, *, hand=False, color=(0, 0, 0)):
        import pymupdf

        font = "hand" if hand and self.st.hand_font else self.pfont
        if hand and self.st.hand_font:
            size = size * self.rng.uniform(1.15, 1.4)
            y += self.rng.uniform(-1.5, 1.5)
            angle = self.rng.uniform(-2.5, 2.5)
            color = (0.05, 0.1, 0.35) if self.rng.random() < 0.6 else (0, 0, 0)
            self.page.insert_text(
                (x, y),
                s,
                fontsize=size,
                fontname=font,
                color=color,
                morph=(pymupdf.Point(x, y), pymupdf.Matrix(1, 1).prerotate(angle)),
            )
        else:
            self.page.insert_text((x, y), s, fontsize=size, fontname=font, color=color)

    def width(self, s, size=10) -> float:
        import pymupdf

        if self.pfont in ("helv", "tiro", "cour"):
            return pymupdf.get_text_length(s, fontname=self.pfont, fontsize=size)
        return len(s) * size * 0.55

    def line(self, a, b, width=0.6):
        self.page.draw_line(a, b, color=(0, 0, 0), width=width)

    def rect(self, r, width=0.6):
        self.page.draw_rect(r, color=(0, 0, 0), width=width)


def _header(w: _Writer, fake, rng, st: Style, doc_type: str, y: float) -> float:
    if st.fax_header:
        day = f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/2026"
        stamp = f"{day} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}"
        w.text(36, 20, f"FROM: {fake.numerify('(###) 555-0###')}   {stamp}   P.1", 8)
    w.text(36, y, fake.company(), 14)
    w.text(36, y + 15, fake.street_address() + ", " + fake.city(), 8.5)
    w.text(
        36,
        y + 26,
        f"Tel {fake.numerify('(###) 555-0###')}   Fax {fake.numerify('(###) 555-0###')}",
        8.5,
    )
    w.text(36, y + 56, st.title, 17)
    w.line((36, y + 64), (W - 36, y + 64), 1.0)
    return y + 88


def _field_rows(doc_type: str, printed: dict, st: Style, fake) -> list[tuple[str, str, str | None]]:
    """(key, label, value) rows in page order, with a couple of distractor rows mixed in."""
    keys = [k for k in printed]
    rows = [(k, st.labels[k], printed[k]) for k in keys]
    distract = {
        "clinic_referral": [
            ("_phone", "Patient Phone", fake.numerify("(###) 555-0###")),
            ("_clinic", "Referred To", f"{fake.last_name()} Specialty Clinic"),
        ],
        "rfq": [("_contact", "Buyer", fake.name()), ("_terms", "Payment Terms", "Net 30")],
        "insurance_claim": [
            ("_phone", "Contact Phone", fake.numerify("(###) 555-0###")),
            ("_adjuster", "Adjuster", "TBD"),
        ],
    }[doc_type]
    for d in distract:
        rows.insert(min(len(rows), 2 + len(rows) // 2), d)
    return rows


def _checkbox_value(value: str | None, options) -> str:
    return "   ".join(f"[{'X' if o == value else '  '}] {o}" for o in options)


def _render_fields(w: _Writer, rows, st: Style, y: float, doc_type: str) -> float:
    blank_line = "_______________"
    if st.layout == "boxed":
        colw, boxh = (W - 72 - 12) / 2, 38
        for i, (k, label, val) in enumerate(rows):
            col, row = i % 2, i // 2
            x0, y0 = 36 + col * (colw + 12), y + row * (boxh + 6)
            if k == "urgency" and st.checkbox_urgency:
                w.rect((x0, y0, x0 + colw, y0 + boxh))
                w.text(x0 + 4, y0 + 10, label.upper(), 7)
                w.text(x0 + 6, y0 + 29, _checkbox_value(val, URGENCY), 9.5)
                continue
            w.rect((x0, y0, x0 + colw, y0 + boxh))
            w.text(x0 + 4, y0 + 10, label.upper(), 7)
            if val:
                w.text(x0 + 8, y0 + 29, val, 11, hand=True)
        return y + ((len(rows) + 1) // 2) * (boxh + 6) + 10
    if st.layout == "colon":
        two_col = len(rows) > 8
        lh = 24
        for i, (_k, label, val) in enumerate(rows):
            col = i % 2 if two_col else 0
            row = i // 2 if two_col else i
            x0, y0 = 36 + col * 282, y + row * lh
            w.text(x0, y0, f"{label}:", 10)
            lx = x0 + w.width(f"{label}:", 10) + 8
            if st.hand_font:
                w.line((lx, y0 + 2), (x0 + (270 if two_col else 520), y0 + 2), 0.5)
            if val:
                w.text(lx + 2, y0 - 1 if st.hand_font else y0, val, 10.5, hand=True)
            elif not st.hand_font:
                w.text(lx, y0, blank_line, 10)
        n = (len(rows) + 1) // 2 if two_col else len(rows)
        return y + n * lh + 10
    if st.layout == "table":
        rh, split = 24, 210
        for i, (_k, label, val) in enumerate(rows):
            y0 = y + i * rh
            w.rect((36, y0, W - 36, y0 + rh), 0.5)
            w.line((36 + split, y0), (36 + split, y0 + rh), 0.5)
            w.text(42, y0 + 16, label, 9.5)
            if val:
                w.text(36 + split + 8, y0 + 16, val, 10.5, hand=True)
        return y + len(rows) * rh + 14
    raise ValueError(st.layout)


def _render_letter(w: _Writer, doc_type: str, printed: dict, st: Style, y: float, fake) -> float:
    p = {k: (v if v is not None else None) for k, v in printed.items()}
    if doc_type == "clinic_referral":
        parts = [
            f"Date: {p['referral_date']}",
            "",
            f"Dear Dr. {fake.last_name()},",
            "",
            f"I am referring my patient {p['patient_name']} (DOB {p['dob']}) for evaluation.",
            f"Diagnosis: {p['diagnosis_code']}"
            + (f" - {p['diagnosis_text']}." if p["diagnosis_text"] else "."),
            f"Insurance: {p['insurer']}"
            + (f", Member ID {p['member_id']}." if p["member_id"] else "."),
            (
                f"Urgency: {p['urgency']}."
                if p["urgency"]
                else "Please schedule at your convenience."
            ),
            "",
            "Sincerely,",
            f"{p['referring_provider']}",
            (f"NPI {p['npi']}" if p["npi"] else ""),
        ]
    else:
        parts = [
            f"Date: {_fmt_date(date(2026, 12, 1), st.date_fmt)}",
            "",
            "To the Claims Department,",
            "",
            f"I wish to report a loss under policy number {p['policy_number']}.",
            f"The incident took place on {p['incident_date']}.",
            (f"Type of claim: {p['claim_type']}." if p["claim_type"] else ""),
            f"The amount claimed is {p['amount']}.",
            "Supporting documents are attached.",
            "",
            "Regards,",
            f"Claimant: {p['claimant']}",
        ]
    for line in parts:
        if line:
            w.text(48, y, line, 11)
        y += 18
    return y + 10


def _render_items(w: _Writer, items: list[dict], st: Style, y: float, rng) -> float:
    hdr = {k: rng.choice(v) for k, v in ITEM_HEADERS.items()}
    xs = [36, 146, 436, 496, W - 36]
    w.text(36, y, "Items requested:", 10.5)
    y += 10
    rh = 22
    cols = ["part_no", "description", "qty", "unit"]
    w.rect((xs[0], y, xs[-1], y + rh), 0.7)
    for i, c in enumerate(cols):
        w.text(xs[i] + 5, y + 15, hdr[c], 9.5)
    for x in xs[1:-1]:
        w.line((x, y), (x, y + rh * (len(items) + 1)), 0.5)
    for r, it in enumerate(items, 1):
        y0 = y + r * rh
        w.rect((xs[0], y0, xs[-1], y0 + rh), 0.5)
        for i, c in enumerate(cols):
            w.text(xs[i] + 5, y0 + 15, str(it[c]), 10, hand=(c in ("qty", "unit")))
    return y + (len(items) + 1) * rh + 16


def render_pdf(doc_type: str, rec: dict, printed: dict, st: Style, fonts_dir: Path, fake) -> bytes:
    import pymupdf

    rng = random.Random(st.seed)
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    w = _Writer(page, st, fonts_dir, rng)
    y = _header(w, fake, rng, st, doc_type, 44)
    if st.layout == "letter":
        y = _render_letter(w, doc_type, printed, st, y, fake)
    else:
        y = _render_fields(w, _field_rows(doc_type, printed, st, fake), st, y, doc_type)
    if doc_type == "rfq":
        y = _render_items(w, rec["line_items"], st, y, rng)
    w.text(36, min(H - 70, y + 14), "Signature: ______________________", 9.5)
    if st.stamp:
        _stamp(page, rng, fake)
    if st.extra_page:
        p2 = doc.new_page(width=W, height=H)
        w2 = _Writer(p2, st, fonts_dir, rng)
        w2.text(36, 60, "Terms and Notes", 14)
        yy = 90
        for _ in range(14):
            w2.text(36, yy, fake.sentence(nb_words=14)[:95], 9.5)
            yy += 16
    return doc.tobytes()


def _stamp(page, rng, fake):
    import pymupdf

    x, y = rng.uniform(330, 470), rng.uniform(70, 560)
    r = pymupdf.Rect(x, y, x + 120, y + 42)
    red = (0.75, 0.1, 0.1)
    angle = rng.uniform(-14, 14)
    m = pymupdf.Matrix(1, 1).prerotate(angle)
    shape = page.new_shape()
    shape.draw_rect(r)
    shape.finish(color=red, width=1.6, morph=(r.tl, m))
    shape.commit()
    word = rng.choice(["RECEIVED", "FAXED", "COPY", "SCANNED"])
    page.insert_text(
        (x + 10, y + 18), word, fontsize=13, fontname="helv", color=red, morph=(r.tl, m)
    )
    page.insert_text(
        (x + 10, y + 34),
        f"{rng.choice(['JAN', 'MAR', 'JUN', 'SEP', 'NOV'])} {rng.randint(1, 28)} 2026",
        fontsize=10,
        fontname="helv",
        color=red,
        morph=(r.tl, m),
    )


# --------------------------------------------------------------------- degrade
def degrade(img: np.ndarray, level: str, seed: int) -> np.ndarray:
    """img: HxWx3 uint8 at 200 DPI. Returns a grayscale page image (fax is ~1-bit)."""
    import cv2
    from augraphy import (
        BleedThrough,
        BrightnessTexturize,
        DirtyDrum,
        Faxify,
        Folding,
        Geometric,
        InkBleed,
        LowInkRandomLines,
        NoiseTexturize,
        SubtleNoise,
    )

    random.seed(seed)
    np.random.seed(seed % (2**32))
    rng = random.Random(seed)
    if level == "clean":
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    def maybe(aug, p):
        nonlocal img
        if rng.random() < p:
            out = aug(img, force=True)
            out = out[0] if isinstance(out, tuple) else out
            img = out if out.ndim == 3 else cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)

    if level == "office":
        maybe(InkBleed(intensity_range=(0.1, 0.3)), 0.5)
        maybe(LowInkRandomLines(count_range=(3, 8)), 0.3)
        maybe(Folding(fold_count=1), 0.3)
        maybe(BrightnessTexturize(), 0.5)
        maybe(NoiseTexturize(sigma_range=(2, 4)), 0.4)
        maybe(SubtleNoise(), 0.8)
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 0.8))
        # sub-degree skew; augraphy's Geometric only takes whole degrees
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-1.5, 1.5), 1.0)
        img = cv2.warpAffine(img, m, (w, h), borderValue=(255, 255, 255))
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        ok, buf = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(45, 70)])
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

    # bad fax: low vertical resolution, skew, halftone, drum streaks, bleed, folds
    maybe(InkBleed(intensity_range=(0.3, 0.6)), 0.7)
    maybe(BleedThrough(), 0.2)
    maybe(Folding(fold_count=rng.randint(1, 2)), 0.5)
    maybe(DirtyDrum(), 0.6)
    maybe(LowInkRandomLines(count_range=(5, 15)), 0.5)
    maybe(Geometric(rotate_range=(-3, 3)), 1.0)
    h, w = img.shape[:2]
    img = cv2.resize(
        img, (int(w * 0.62), int(h * 0.49)), interpolation=cv2.INTER_AREA
    )  # ~124x98 dpi
    img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.4, 1.0))
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    out = Faxify(monochrome=1, halftone=rng.choice([0, 1]))(img, force=True)
    out = out[0] if isinstance(out, tuple) else out
    g = out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    noise = (np.random.random(g.shape) < rng.uniform(0.001, 0.004)) * 255
    g = np.where(noise > 0, 255 - g, g).astype(np.uint8)  # salt & pepper fax specks
    return g


def rasterize(pdf_bytes: bytes, dpi: int = 200) -> list[np.ndarray]:
    import pymupdf

    out = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for p in doc:
            pix = p.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB)
            out.append(np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3).copy())
    return out


def images_to_pdf(pages: list[np.ndarray], level: str) -> bytes:
    """Image-only PDF (no text layer), like a scanner or fax server would produce."""
    import cv2
    import pymupdf

    doc = pymupdf.open()
    for g in pages:
        if level == "fax":
            ok, buf = cv2.imencode(".png", g, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        else:
            ok, buf = cv2.imencode(
                ".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 75 if level == "office" else 85]
            )
        page = doc.new_page(width=W, height=H)
        page.insert_image(page.rect, stream=buf.tobytes())
    return doc.tobytes(garbage=3, deflate=True)


def _build_one(job: dict) -> dict:
    """Render + degrade one document (runs in a worker process)."""
    from faker import Faker

    fake = Faker("en_US")
    fake.seed_instance(job["style"]["seed"])
    st = Style(**job["style"])
    pdf = render_pdf(
        job["doc_type"], job["record"], job["printed"], st, Path(job["fonts_dir"]), fake
    )
    pages = [degrade(img, st.level, st.seed + i) for i, img in enumerate(rasterize(pdf))]
    out = images_to_pdf(pages, st.level)
    Path(job["path"]).write_bytes(out)
    return {"id": job["id"], "pages": len(pages), "bytes": len(out)}


# ---------------------------------------------------------------------- dataset
def _typo(s: str, rng: random.Random) -> str:
    """One small edit inside a word: swap, drop or double a letter, or a sound-alike vowel."""
    words = s.split()
    i = max(range(len(words)), key=lambda j: len(words[j]))
    wd = words[i]
    if len(wd) < 4:
        return s + "e"
    j = rng.randint(1, len(wd) - 2)
    op = rng.choice(["swap", "drop", "double", "vowel"])
    if op == "swap":
        wd = wd[:j] + wd[j + 1] + wd[j] + wd[j + 2 :]
    elif op == "drop":
        wd = wd[:j] + wd[j + 1 :]
    elif op == "double":
        wd = wd[:j] + wd[j] + wd[j:]
    else:
        vowels = "aeiouy"
        k = next((x for x in range(1, len(wd)) if wd[x] in vowels), j)
        wd = wd[:k] + rng.choice([v for v in vowels if v != wd[k]]) + wd[k + 1 :]
    words[i] = wd
    return " ".join(words)


def build_dataset(
    out_dir: Path,
    fonts_dir: Path,
    *,
    per_type: int = 60,
    seed: int = 7,
    workers: int = 8,
    sample_dir: Path | None = None,
    sample_size: int = 15,
) -> dict:
    """Generate the dataset. 80% originals, 10% exact re-sends, 10% near-duplicates."""
    from faker import Faker

    fetch_fonts(fonts_dir)
    rng = random.Random(seed)
    fake = Faker("en_US")
    fake.seed_instance(seed)
    docs_dir = out_dir / "docs"
    if docs_dir.exists():
        shutil.rmtree(docs_dir)
    docs_dir.mkdir(parents=True)

    records: list[dict] = []
    jobs: list[dict] = []
    copies: list[tuple[str, str]] = []
    n_exact = max(1, round(per_type * 0.1))
    n_near = max(1, round(per_type * 0.1))
    n_orig = per_type - n_exact - n_near
    for doc_type in ("clinic_referral", "rfq", "insurance_claim"):
        prefix = {"clinic_referral": "ref", "rfq": "rfq", "insurance_claim": "clm"}[doc_type]
        originals = []
        for i in range(n_orig):
            level = LEVELS[i % 3]
            did = f"{prefix}-{i:03d}"
            rec = make_record(doc_type, rng, fake)
            st = make_style(doc_type, rng, level, rng.randrange(10**9))
            printed = printed_values(doc_type, rec, st, rng)
            meta = _meta(did, doc_type, st, group=did, dup_kind=None, dup_of=None)
            records.append(
                {**meta, "fields": ground_truth(doc_type, rec, st, printed), "printed": printed}
            )
            jobs.append(_job(did, doc_type, rec, printed, st, docs_dir, fonts_dir))
            originals.append((did, rec, st, printed))
        picks = rng.sample(originals, n_exact + n_near)
        for j, (src_id, _rec, _st, _printed) in enumerate(picks[:n_exact]):
            did = f"{prefix}-x{j:02d}"
            src = next(r for r in records if r["id"] == src_id)
            records.append(
                {
                    **src,
                    "id": did,
                    "file": f"{did}.pdf",
                    "group": src_id,
                    "dup_kind": "exact",
                    "dup_of": src_id,
                }
            )
            copies.append((src_id, did))
        for j, (src_id, rec, st, printed) in enumerate(picks[n_exact:]):
            did = f"{prefix}-n{j:02d}"
            if j % 2 == 0:  # same record, re-scanned at another degradation level
                level = rng.choice([lv for lv in LEVELS if lv != st.level])
                st2 = Style(**{**st.__dict__, "level": level, "seed": rng.randrange(10**9)})
                rec2, printed2, kind = rec, printed, "near_rescan"
            else:  # same person / RFQ / policy, re-typed with a typo, new layout
                rec2 = json.loads(json.dumps(rec))
                key = {
                    "clinic_referral": "patient_name",
                    "rfq": "supplier",
                    "insurance_claim": "claimant",
                }[doc_type]
                rec2[key] = _typo(rec2[key], rng)
                st2 = make_style(doc_type, rng, rng.choice(LEVELS), rng.randrange(10**9))
                st2 = Style(**{**st2.__dict__, "blanks": ()})
                printed2 = printed_values(doc_type, rec2, st2, rng)
                kind = "near_typo"
            meta = _meta(did, doc_type, st2, group=src_id, dup_kind=kind, dup_of=src_id)
            records.append(
                {**meta, "fields": ground_truth(doc_type, rec2, st2, printed2), "printed": printed2}
            )
            jobs.append(_job(did, doc_type, rec2, printed2, st2, docs_dir, fonts_dir))

    # split by duplicate group, so a document and its duplicates are always on the same side
    groups = sorted({r["group"] for r in records})
    rng.shuffle(groups)
    test_groups = set(groups[: len(groups) // 2])
    for r in records:
        r["split"] = "test" if r["group"] in test_groups else "dev"

    log.info("rendering %d documents with %d workers", len(jobs), workers)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        stats = {s["id"]: s for s in ex.map(_build_one, jobs)}
    for src_id, did in copies:
        shutil.copyfile(docs_dir / f"{src_id}.pdf", docs_dir / f"{did}.pdf")
        stats[did] = {**stats[src_id], "id": did}
    for r in records:
        r["pages"] = stats[r["id"]]["pages"]
        r["sha256"] = hashlib.sha256((docs_dir / r["file"]).read_bytes()).hexdigest()

    gt_path = out_dir / "ground_truth.jsonl"
    gt_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    summary = {
        "documents": len(records),
        "seed": seed,
        "per_type": per_type,
        "by_split": {s: sum(r["split"] == s for r in records) for s in ("dev", "test")},
        "by_level": {lv: sum(r["level"] == lv for r in records) for lv in LEVELS},
        "duplicates": {
            k: sum(r["dup_kind"] == k for r in records)
            for k in ("exact", "near_rescan", "near_typo")
        },
        "pages": sum(r["pages"] for r in records),
        "megabytes": round(sum(stats[r["id"]]["bytes"] for r in records) / 1e6, 1),
    }
    (out_dir / "dataset.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if sample_dir is not None:
        write_sample(records, docs_dir, sample_dir, sample_size, rng)
    return summary


def write_sample(records: list[dict], docs_dir: Path, sample_dir: Path, n: int, rng) -> None:
    """A small committed sample from the dev split: every type and level, one duplicate pair."""
    dev = [r for r in records if r["split"] == "dev"]
    pick: list[dict] = []
    pair = next((r for r in dev if r["dup_kind"] == "exact"), None)
    if pair:
        pick += [next(r for r in dev if r["id"] == pair["dup_of"]), pair]
    near = next((r for r in dev if r["dup_kind"] == "near_typo"), None)
    if near:
        pick += [next(r for r in dev if r["id"] == near["dup_of"]), near]
    for t in ("clinic_referral", "rfq", "insurance_claim"):
        for lv in LEVELS:
            cands = [
                r
                for r in dev
                if r["doc_type"] == t and r["level"] == lv and r not in pick and not r["dup_kind"]
            ]
            if cands and len(pick) < n:
                pick.append(rng.choice(cands))
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    (sample_dir / "docs").mkdir(parents=True)
    for r in pick:
        shutil.copyfile(docs_dir / r["file"], sample_dir / "docs" / r["file"])
    (sample_dir / "ground_truth.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in pick), encoding="utf-8"
    )


def _meta(did, doc_type, st: Style, *, group, dup_kind, dup_of) -> dict:
    return {
        "id": did,
        "file": f"{did}.pdf",
        "doc_type": doc_type,
        "level": st.level,
        "layout": st.layout,
        "font": st.hand_font or st.print_font,
        "handwritten": st.hand_font is not None,
        "blanks": list(st.blanks),
        "group": group,
        "dup_kind": dup_kind,
        "dup_of": dup_of,
        "seed": st.seed,
    }


def _job(did, doc_type, rec, printed, st: Style, docs_dir: Path, fonts_dir: Path) -> dict:
    return {
        "id": did,
        "doc_type": doc_type,
        "record": rec,
        "printed": printed,
        "style": dict(st.__dict__),
        "path": str(docs_dir / f"{did}.pdf"),
        "fonts_dir": str(fonts_dir),
    }


def load_ground_truth(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def preview_png(pdf_path: Path, page: int = 1, dpi: int = 100) -> bytes:
    import pymupdf

    with pymupdf.open(pdf_path) as d:
        return d[page - 1].get_pixmap(dpi=dpi).tobytes("png")


__all__ = ["build_dataset", "fetch_fonts", "load_ground_truth", "npi_valid", "io"]
