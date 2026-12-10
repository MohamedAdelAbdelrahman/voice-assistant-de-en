"""Write ``companies/muster_feinkost/docs/product_sheets.pdf``: two fictional product sheets.

The example company needs one PDF to show that ``ask_knowledge`` reads PDFs
(through ``pypdf``). This writes a minimal text PDF by hand (Helvetica,
WinAnsi encoding, one sheet per page), so no PDF library is needed to rebuild it.

Usage:
    python scripts/make_product_sheets_pdf.py
"""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "companies" / "muster_feinkost" / "docs" / "product_sheets.pdf"

PAGES = [
    [
        "Product sheet: Käsespätzle 400 g tray",
        "Article number 40-118. Fictional product of Muster Feinkost GmbH.",
        "Ingredients: egg noodles (wheat flour, egg), Emmental cheese 30 %, onions, rapeseed oil, salt.",
        "Allergens: wheat (gluten), egg, milk.",
        "Packaging: PP tray 180 x 130 mm, top film PET/PE 42 micrometres, modified atmosphere.",
        "Sealing temperature: 170 to 180 degrees Celsius, sealing time 1.2 seconds.",
        "Net weight: 400 g, tolerated minimum 391 g at the checkweigher.",
        "Storage: chilled at 2 to 7 degrees Celsius. Shelf life: 21 days from production.",
        "Runs on line 2 after allergen-free products (see the allergen changeover SOP).",
    ],
    [
        "Product sheet: Kartoffelsalat 500 g tub",
        "Article number 40-205. Fictional product of Muster Feinkost GmbH.",
        "Ingredients: potatoes 70 %, mayonnaise (rapeseed oil, egg yolk, mustard), gherkins, onions, vinegar, salt.",
        "Allergens: egg, mustard.",
        "Packaging: PP tub 500 ml with sealing film PET/PP 50 micrometres and snap lid.",
        "Sealing temperature: 185 to 195 degrees Celsius, sealing time 1.5 seconds.",
        "Net weight: 500 g, tolerated minimum 485 g at the checkweigher.",
        "Storage: chilled at 2 to 7 degrees Celsius. Shelf life: 14 days from production.",
        "Runs last on the day because of egg and mustard (see the allergen changeover SOP).",
    ],
]


def _escape(text: str) -> bytes:
    raw = text.encode("cp1252")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def _page_stream(lines: list[str]) -> bytes:
    out = [b"BT", b"/F1 16 Tf", b"50 790 Td", b"(" + _escape(lines[0]) + b") Tj", b"/F1 10 Tf", b"0 -30 Td"]
    for line in lines[1:]:
        out += [b"(" + _escape(line) + b") Tj", b"0 -18 Td"]
    out.append(b"ET")
    return b"\n".join(out)


def build() -> bytes:
    objects: list[bytes] = []
    n_pages = len(PAGES)
    page_ids = [4 + 2 * i for i in range(n_pages)]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(b"<< /Type /Pages /Kids [" + b" ".join(f"{p} 0 R".encode() for p in page_ids)
                   + f"] /Count {n_pages} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    for i, lines in enumerate(PAGES):
        content_id = page_ids[i] + 1
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> "
                       f"/Contents {content_id} 0 R >>".encode())
        stream = _page_stream(lines)
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for no, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{no} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        pdf += f"{off:010d} 00000 n \n".encode()
    pdf += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(pdf)


if __name__ == "__main__":
    OUT.write_bytes(build())
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
