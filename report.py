"""PDF defect reports for images checked in the web app.

build_report(entries, out_path) writes one report: a single-image report for one entry, or a batch report
(summary table + a section per faulty image) for several. Each entry is a dict:
    {"name": original file name, "result": FaultDetector.predict(..., locate=True), "image": annotated JPEG path}
reportlab is imported lazily so the app's start-up memory does not grow until the first report is made.
"""
from datetime import datetime, timezone
from xml.sax.saxutils import escape

from PIL import Image as PILImage

DEFECT_INFO = {
    "missing-cap": {
        "title": "Missing cap", "priority": "High",
        "about": "A glass disc (cap) appears to be missing or broken in the insulator string.",
        "action": "A missing disc shortens the string's insulation and raises the risk of flashover. Confirm on "
                  "site and replace the damaged unit. Check the remaining discs at the same visit.",
    },
    "rust": {
        "title": "Rust / corrosion", "priority": "Medium",
        "about": "Rust or corrosion on the metal hardware.",
        "action": "Corrosion weakens load-bearing fittings over time. Inspect closely to judge how deep it goes. "
                  "Clean and treat surface rust, or replace the part if metal has been lost.",
    },
    "bird-nest": {
        "title": "Bird nest", "priority": "High",
        "about": "A bird nest on or next to the line hardware.",
        "action": "Dry nesting material close to line hardware is a fire and flashover hazard. Remove the nest, "
                  "following local wildlife rules, and consider a bird deterrent.",
    },
    None: {
        "title": "No defect found", "priority": "None",
        "about": "The model found no defect in this image.",
        "action": "No action needed from this image. Keep the component on the routine inspection cycle.",
    },
}

METHOD_NOTE = (
    "<b>How to read this report.</b> The verdict comes from an EfficientNet-B0 classifier trained on the InsPLAD "
    "power-line dataset. On 6,417 held-out test images it reached ROC-AUC 0.995 and caught 96% of faults. "
    "An image is flagged FAULTY when its fault probability is at or above the threshold shown. "
    "The model labels the whole image and does not output boxes. The red boxes come from its activation map, "
    "which shows the parts of the image that drove the defect score. Treat them as approximate pointers, not "
    "measured outlines. The model reports one defect type per image and was trained on five component types "
    "(glass insulator, lightning-rod suspension, polymer-insulator upper shackle, vari-grip, yoke suspension) "
    "in cropped single-component photos. Suggested priority and actions are general guidance based on the "
    "defect type, not model output. Confirm every finding by visual inspection before maintenance work is scheduled."
)


def _pct(v):
    return f"{100 * v:.1f}%"


def build_report(entries, out_path):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    RED, GREEN = colors.HexColor("#C62828"), colors.HexColor("#2E7D32")
    INK, MUTED = colors.HexColor("#1F2933"), colors.HexColor("#5F6B7A")
    RULE, HEAD_BG = colors.HexColor("#D5DAE1"), colors.HexColor("#EEF1F5")
    H1 = ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=INK,
                        alignment=TA_LEFT, spaceAfter=2)
    H2 = ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=INK,
                        spaceBefore=8, spaceAfter=4)
    SUB = ParagraphStyle("Sub", fontName="Helvetica", fontSize=9, leading=12, textColor=MUTED)
    BODY = ParagraphStyle("Body", fontName="Helvetica", fontSize=9, leading=12.5, textColor=INK)
    SMALL = ParagraphStyle("Small", parent=BODY, fontSize=7.5, leading=10, textColor=MUTED)
    CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8.5, leading=11)
    CELLB = ParagraphStyle("CellB", parent=CELL, fontName="Helvetica-Bold")
    KEY = ParagraphStyle("Key", parent=CELL, textColor=MUTED)
    BANNER = ParagraphStyle("Banner", fontName="Helvetica-Bold", fontSize=13, leading=17,
                            textColor=colors.white)

    generated = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    page_w = A4[0] - 36 * mm

    def img_flowable(path, max_w, max_h):
        w, h = PILImage.open(path).size
        s = min(max_w / w, max_h / h)
        return Image(str(path), width=w * s, height=h * s)

    def info(r):
        return DEFECT_INFO[r["defect_type"]]

    def details_rows(r):
        cp = r["class_probabilities"]
        names = {"good": "good", "rust": "rust", "missing-cap": "missing cap", "bird-nest": "bird nest"}
        scores = ", ".join(f"{names.get(c, c)} {_pct(v)}" for c, v in sorted(cp.items(), key=lambda kv: -kv[1]))
        regions = "<br/>".join(f"D{k}: x {g['box'][0]}-{g['box'][2]}, y {g['box'][1]}-{g['box'][3]} px"
                               for k, g in enumerate(r.get("regions", []), 1)) or "None"
        color = "#C62828" if r["faulty"] else "#2E7D32"
        return [
            ["Verdict", f"<font color='{color}'><b>{r['label']}</b></font>"],
            ["Defect type", f"<b>{info(r)['title']}</b>"],
            ["Fault probability", f"<b>{_pct(r['fault_probability'])}</b> "
                                  f"(flagged at {_pct(r['threshold'])} or above)"],
            ["Class scores", scores],
            ["Marked region(s)", regions],
            ["Suggested priority", f"<b>{info(r)['priority']}</b>"],
        ]

    def details_table(r, widths):
        t = Table([[Paragraph(k, KEY), Paragraph(v, CELL)] for k, v in details_rows(r)], colWidths=widths)
        t.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -2), 0.4, RULE),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ]))
        return t

    def caption(e):
        r = e["result"]
        boxes = " Red boxes mark where the model found the defect." if r.get("regions") else ""
        return Paragraph(f"File: {escape(e['name'])} ({r['width']} x {r['height']} px).{boxes}", SMALL)

    def about(r):
        i = info(r)
        return [Paragraph(f"<b>About this finding.</b> {i['about']}", BODY), Spacer(1, 2),
                Paragraph(f"<b>Risk and recommended action.</b> {i['action']}", BODY)]

    def banner(r):
        if r["faulty"]:
            text = f"FAULTY  |  {info(r)['title']}  |  fault probability {_pct(r['fault_probability'])}"
        else:
            text = f"NOT FAULTY  |  fault probability {_pct(r['fault_probability'])}"
        t = Table([[Paragraph(text, BANNER)]], colWidths=[page_w])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), RED if r["faulty"] else GREEN),
                               ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                               ("LEFTPADDING", (0, 0), (-1, -1), 9)]))
        return t

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 10 * mm, f"Transmission-line defect report  |  generated {generated}")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    title = "Transmission-Line Component Defect Report"
    story = [Paragraph(title, H1)]
    if len(entries) == 1:
        e = entries[0]
        r = e["result"]
        story += [
            Paragraph(f"Generated {generated}  |  Image: {escape(e['name'])}", SUB), Spacer(1, 8),
            banner(r), Spacer(1, 8),
            img_flowable(e["image"], page_w, 118 * mm), caption(e), Spacer(1, 6),
            details_table(r, [32 * mm, page_w - 32 * mm]), Spacer(1, 6),
            *about(r), Spacer(1, 8),
            Paragraph(METHOD_NOTE, SMALL),
        ]
    else:
        faulty = [e for e in entries if e["result"]["faulty"]]
        counts = {}
        for e in faulty:
            t = info(e["result"])["title"]
            counts[t] = counts.get(t, 0) + 1
        breakdown = (" (" + ", ".join(f"{n} {t.lower()}" for t, n in counts.items()) + ")") if counts else ""
        story += [
            Paragraph(f"Generated {generated}  |  {len(entries)} images checked", SUB), Spacer(1, 8),
            Paragraph(f"<b>Result: {len(faulty)} of {len(entries)} images flagged FAULTY{breakdown}.</b>", BODY),
            Spacer(1, 6),
        ]
        head = ["#", "Image", "Verdict", "Defect type", "Fault prob.", "Priority"]
        data = [[Paragraph(h, CELLB) for h in head]]
        for i, e in enumerate(entries, 1):
            r = e["result"]
            color = "#C62828" if r["faulty"] else "#2E7D32"
            data.append([Paragraph(str(i), CELL), Paragraph(escape(e["name"]), CELL),
                         Paragraph(f"<font color='{color}'><b>{r['label']}</b></font>", CELL),
                         Paragraph(info(r)["title"] if r["faulty"] else "-", CELL),
                         Paragraph(_pct(r["fault_probability"]), CELL),
                         Paragraph(info(r)["priority"] if r["faulty"] else "-", CELL)])
        t = Table(data, colWidths=[8 * mm, 62 * mm, 26 * mm, 30 * mm, 20 * mm, 28 * mm], repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), HEAD_BG), ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        story += [t, Spacer(1, 4)]
        if faulty:
            story.append(Paragraph("Faulty images", H2))
        for e in faulty:
            r = e["result"]
            n = entries.index(e) + 1
            left = [img_flowable(e["image"], 82 * mm, 82 * mm), caption(e)]
            pair = Table([[left, details_table(r, [27 * mm, 63 * mm])]], colWidths=[84 * mm, 90 * mm])
            pair.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                      ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
            story.append(KeepTogether([
                Paragraph(f"{n}. {escape(e['name'])}: {info(r)['title']}", H2), pair, Spacer(1, 4),
                *about(r), Spacer(1, 6),
            ]))
        story += [Spacer(1, 6), Paragraph(METHOD_NOTE, SMALL)]

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm, title=title)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return str(out_path)
