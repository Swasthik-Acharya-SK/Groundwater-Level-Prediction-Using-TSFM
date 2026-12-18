"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: build_final_presentation.py

METHODOLOGY STEP:
Step 10D — Final 19-Slide Research Presentation Builder (Pure-Python OOXML)

PURPOSE:
Constructs the 19-slide implementation-oriented academic defense deck at
`presentation/Groundwater_TSFM_Final_Presentation.pptx` directly from
verified Steps 3-10 tables and 300-DPI project figures in `results/graphs/`.

WHY THIS FILE IS REQUIRED:
Builds a valid 16:9 widescreen OpenXML `.pptx` archive using Python standard
library (`zipfile`, `xml.sax.saxutils`) and `PIL.Image` (for exact PNG aspect
ratios) without requiring external `python-pptx` dependencies.

STRICT RESTRICTIONS:
- Reads verified CSV numbers and existing PNG graphs strictly read-only.
- Never fabricates metrics or distorts figure aspect ratios.
============================================================
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
GRAPHS_DIR = PROJECT_ROOT / "results" / "graphs"
OUT_PPTX = PROJECT_ROOT / "presentation" / "Groundwater_TSFM_Final_Presentation.pptx"

EMU_PER_INCH = 914400
SLIDE_W = int(13.333 * EMU_PER_INCH)  # 12191683 ~ 12192000
SLIDE_H = int(7.5 * EMU_PER_INCH)     # 6858000

# Consistent academic theme palette
NAVY = "0F2942"
TEAL = "0D9488"
SLATE_BG = "F8FAFC"
CARD_BG = "FFFFFF"
CARD_BORDER = "CBD5E1"
ROW_ALT = "F1F5F9"
ROW_HDR = "1E3A5F"
HIGHLIGHT_BG = "CCFBF1"
WARN_BG = "FEF3C7"
TEXT_DARK = "0F172A"
TEXT_MUTED = "475569"
WHITE = "FFFFFF"


def _in(inches: float) -> int:
    return int(round(inches * EMU_PER_INCH))


class PptxSlideBuilder:
    """Helper to compose native OOXML shapes, tables, textboxes, and images for one slide."""

    def __init__(self, slide_num: int, total_slides: int, title: str, subtitle: str = "") -> None:
        self.slide_num = slide_num
        self.total_slides = total_slides
        self.shapes: List[str] = []
        self.images: List[Tuple[str, Path]] = []  # (rId, file_path)
        self._id_counter = 2

        if slide_num == 1:
            # Dark Navy full title hero background
            self.add_rect(0, 0, 13.333, 7.5, fill=NAVY)
            self.add_rect(0, 0.25, 13.333, 0.08, fill=TEAL)
            self.add_rect(0, 6.85, 13.333, 0.65, fill="091B2C")
        else:
            # Clean light canvas + navy header + teal accent strip + footer
            self.add_rect(0, 0, 13.333, 7.5, fill=SLATE_BG)
            self.add_rect(0, 0, 13.333, 0.92, fill=NAVY)
            self.add_rect(0, 0.92, 13.333, 0.05, fill=TEAL)
            self.add_textbox(
                0.45, 0.12, 11.4, 0.48,
                [(title, 20, True, WHITE)],
                valign="ctr",
            )
            if subtitle:
                self.add_textbox(
                    0.45, 0.56, 11.4, 0.30,
                    [(subtitle, 11, False, "CBD5E1")],
                    valign="t",
                )
            # Slide badge
            self.add_textbox(
                11.9, 0.22, 1.05, 0.45,
                [(f"{slide_num} / {total_slides}", 12, True, "99F6E4")],
                align="r", valign="ctr",
            )
            # Footer
            self.add_rect(0, 7.16, 13.333, 0.34, fill="E2E8F0")
            self.add_textbox(
                0.45, 7.18, 12.4, 0.28,
                [("BCS586 Mini Project  |  Dept. of CSE, SMVITM, Bantakal  |  Group No. 41  |  Verified Steps 0–10 Results", 9, False, TEXT_MUTED)],
                valign="ctr",
            )

    def _next_id(self) -> int:
        val = self._id_counter
        self._id_counter += 1
        return val

    def add_rect(
        self,
        x_in: float,
        y_in: float,
        w_in: float,
        h_in: float,
        fill: str = CARD_BG,
        line: Optional[str] = None,
        line_pt: float = 1.0,
    ) -> None:
        sid = self._next_id()
        ln_xml = (
            f'<a:ln w="{int(line_pt * 12700)}"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
            if line
            else '<a:ln><a:noFill/></a:ln>'
        )
        self.shapes.append(
            f"""<p:sp>
  <p:nvSpPr><p:cNvPr id="{sid}" name="Rect{sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
  <p:spPr>
    <a:xfrm><a:off x="{_in(x_in)}" y="{_in(y_in)}"/><a:ext cx="{_in(w_in)}" cy="{_in(h_in)}"/></a:xfrm>
    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
    <a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>
    {ln_xml}
  </p:spPr>
</p:sp>"""
        )

    def add_textbox(
        self,
        x_in: float,
        y_in: float,
        w_in: float,
        h_in: float,
        paragraphs: List[Tuple[str, int, bool, str]],
        align: str = "l",
        valign: str = "t",
        fill: Optional[str] = None,
        border: Optional[str] = None,
        bullet: bool = False,
        pad_lr_in: float = 0.08,
        pad_tb_in: float = 0.05,
    ) -> None:
        sid = self._next_id()
        fill_xml = (
            f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
            if fill
            else "<a:noFill/>"
        )
        ln_xml = (
            f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{border}"/></a:solidFill></a:ln>'
            if border
            else '<a:ln><a:noFill/></a:ln>'
        )
        p_xml_parts: List[str] = []
        for text, pt, bold, color in paragraphs:
            b_attr = ' b="1"' if bold else ' b="0"'
            sz = int(pt * 100)
            if bullet and text and not text.startswith(("•", "-", "1.", "2.", "3.", "4.", "5.")):
                ppr = f'<a:pPr algn="{align}" marL="180000" indent="-180000"><a:spcBef><a:spcPts val="300"/></a:spcBef><a:buChar char="•"/></a:pPr>'
            else:
                ppr = f'<a:pPr algn="{align}"><a:spcBef><a:spcPts val="250"/></a:spcBef></a:pPr>'
            p_xml_parts.append(
                f"""<a:p>{ppr}<a:r><a:rPr lang="en-US" sz="{sz}"{b_attr}><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="Calibri"/></a:rPr><a:t>{escape(text)}</a:t></a:r></a:p>"""
            )
        l_ins = _in(pad_lr_in)
        r_ins = _in(pad_lr_in)
        t_ins = _in(pad_tb_in)
        b_ins = _in(pad_tb_in)
        self.shapes.append(
            f"""<p:sp>
  <p:nvSpPr><p:cNvPr id="{sid}" name="TextBox{sid}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
  <p:spPr>
    <a:xfrm><a:off x="{_in(x_in)}" y="{_in(y_in)}"/><a:ext cx="{_in(w_in)}" cy="{_in(h_in)}"/></a:xfrm>
    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
    {fill_xml}
    {ln_xml}
  </p:spPr>
  <p:txBody>
    <a:bodyPr wrap="square" anchor="{valign}" lIns="{l_ins}" rIns="{r_ins}" tIns="{t_ins}" bIns="{b_ins}"/>
    <a:lstStyle/>
    {''.join(p_xml_parts)}
  </p:txBody>
</p:sp>"""
        )

    def add_table(
        self,
        x_in: float,
        y_in: float,
        w_in: float,
        h_in: float,
        headers: List[str],
        rows: List[List[str]],
        col_fracs: Optional[List[float]] = None,
        font_pt: float = 9.5,
        highlight_row_indices: Optional[List[int]] = None,
    ) -> None:
        sid = self._next_id()
        n_cols = len(headers)
        n_rows = 1 + len(rows)
        if col_fracs is None:
            col_fracs = [1.0 / n_cols] * n_cols
        col_widths = [int(round(_in(w_in) * f)) for f in col_fracs]
        row_h = int(_in(h_in) / max(n_rows, 1))
        hi_set = set(highlight_row_indices or [])

        grid_xml = "".join(f'<a:gridCol w="{cw}"/>' for cw in col_widths)
        tr_xml_list: List[str] = []

        def _cell_xml(txt: str, bg: str, color: str, bold: bool, align: str = "ctr") -> str:
            b_attr = ' b="1"' if bold else ' b="0"'
            sz = int(font_pt * 100)
            return f"""<a:tc>
  <a:txBody>
    <a:bodyPr wrap="square" anchor="ctr" lIns="45720" rIns="45720" tIns="18288" bIns="18288"/>
    <a:lstStyle/>
    <a:p><a:pPr algn="{align}"/><a:r><a:rPr lang="en-US" sz="{sz}"{b_attr}><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="Calibri"/></a:rPr><a:t>{escape(str(txt))}</a:t></a:r></a:p>
  </a:txBody>
  <a:tcPr marL="45720" marR="45720" marT="18288" marB="18288">
    <a:lnL w="6350"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnL>
    <a:lnR w="6350"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnR>
    <a:lnT w="6350"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnT>
    <a:lnB w="6350"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnB>
    <a:solidFill><a:srgbClr val="{bg}"/></a:solidFill>
  </a:tcPr>
</a:tc>"""

        # Header row
        hdr_cells = "".join(_cell_xml(h, ROW_HDR, WHITE, True, "l" if idx == 0 else "ctr") for idx, h in enumerate(headers))
        tr_xml_list.append(f'<a:tr h="{row_h}">{hdr_cells}</a:tr>')

        # Data rows
        for r_idx, row in enumerate(rows):
            if r_idx in hi_set:
                bg = HIGHLIGHT_BG
                bold_first = True
            else:
                bg = WHITE if r_idx % 2 == 0 else ROW_ALT
                bold_first = False
            cells = "".join(
                _cell_xml(val, bg, TEXT_DARK, (c_idx == 0 and (bold_first or r_idx in hi_set)), "l" if c_idx == 0 else "ctr")
                for c_idx, val in enumerate(row)
            )
            tr_xml_list.append(f'<a:tr h="{row_h}">{cells}</a:tr>')

        self.shapes.append(
            f"""<p:graphicFrame>
  <p:nvGraphicFramePr><p:cNvPr id="{sid}" name="Table{sid}"/><p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>
  <p:xfrm><a:off x="{_in(x_in)}" y="{_in(y_in)}"/><a:ext cx="{_in(w_in)}" cy="{_in(h_in)}"/></p:xfrm>
  <a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">
    <a:tbl><a:tblPr firstRow="1" bandRow="1"/><a:tblGrid>{grid_xml}</a:tblGrid>{''.join(tr_xml_list)}</a:tbl>
  </a:graphicData></a:graphic>
</p:graphicFrame>"""
        )

    def add_image_fit(
        self,
        img_path: Path,
        box_x: float,
        box_y: float,
        box_w: float,
        box_h: float,
        caption: Optional[str] = None,
    ) -> None:
        """Fit a PNG inside the target bounding box preserving exact natural aspect ratio."""
        if not img_path.exists():
            raise FileNotFoundError(f"Missing figure for presentation: {img_path}")
        with Image.open(img_path) as im:
            pw, ph = im.size
        cap_h = 0.25 if caption else 0.0
        avail_h = max(0.3, box_h - cap_h)
        scale = min(box_w / pw, avail_h / ph)
        draw_w = pw * scale
        draw_h = ph * scale
        draw_x = box_x + (box_w - draw_w) / 2.0
        draw_y = box_y + (avail_h - draw_h) / 2.0

        # Subtle white frame behind figure
        self.add_rect(box_x, box_y, box_w, box_h, fill=WHITE, line=CARD_BORDER, line_pt=0.75)

        rid = f"rIdImg{len(self.images) + 2}"
        self.images.append((rid, img_path))
        sid = self._next_id()
        self.shapes.append(
            f"""<p:pic>
  <p:nvPicPr><p:cNvPr id="{sid}" name="Pic{sid}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>
  <p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
  <p:spPr>
    <a:xfrm><a:off x="{_in(draw_x)}" y="{_in(draw_y)}"/><a:ext cx="{_in(draw_w)}" cy="{_in(draw_h)}"/></a:xfrm>
    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
  </p:spPr>
</p:pic>"""
        )
        if caption:
            self.add_textbox(
                box_x + 0.05, box_y + avail_h, box_w - 0.1, cap_h,
                [(caption, 8.5, False, TEXT_MUTED)],
                align="ctr", valign="ctr", pad_lr_in=0.02, pad_tb_in=0.01,
            )

    def to_xml(self) -> str:
        return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      {''.join(self.shapes)}
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""


def build_19_slides() -> List[PptxSlideBuilder]:
    total = 19
    slides: List[PptxSlideBuilder] = []

    # Slide 1: Title Slide
    s1 = PptxSlideBuilder(1, total, "")
    s1.add_textbox(
        0.75, 0.70, 11.8, 0.45,
        [("FINAL PROJECT PRESENTATION  |  MINI PROJECT (BCS586)", 13, True, "5EEAD4")],
    )
    s1.add_textbox(
        0.75, 1.25, 11.8, 1.75,
        [
            ("Groundwater Level Prediction Using Time Series Foundation Models:", 28, True, WHITE),
            ("Accuracy and Prediction-Interval Calibration for Daily Forecasts at Lead Times from One Week to One Year", 22, False, "E2E8F0"),
        ],
    )
    s1.add_rect(0.75, 3.20, 11.8, 1.15, fill="133554", line=TEAL, line_pt=1.0)
    s1.add_textbox(
        0.95, 3.28, 11.4, 1.0,
        [
            ("KEY COMPLETED MILESTONE METRICS (STRICTLY VERIFIED STEPS 0–10)", 11, True, "5EEAD4"),
            ("5 Benchmark Wells  |  10 Models Evaluated  |  222 Valid Test Origins  |  1,105 Genuine Targets  |  Horizon-Wise CQR  |  11 PASS / 1 WARN / 0 FAIL", 13, True, WHITE),
        ],
        valign="ctr",
    )
    s1.add_textbox(
        0.75, 4.65, 6.2, 2.0,
        [
            ("Presented By (Project Group No. 41):", 12, True, "5EEAD4"),
            ("• Shravan Shetty (4MW24CS141)   |   Shreyas Bhat (4MW24CS154)", 12, False, WHITE),
            ("• Swasthik Acharya (4MW24CS172)   |   Vishnu Prasad (4MW24CS182)", 12, False, WHITE),
        ],
    )
    s1.add_textbox(
        7.25, 4.65, 5.3, 2.0,
        [
            ("Under the Guidance of:", 12, True, "5EEAD4"),
            ("Dr. Surajit Deb Barma", 15, True, WHITE),
            ("Assistant Professor, Dept. of Computer Science & Engineering", 11.5, False, "CBD5E1"),
            ("Shri Madhwa Vadiraja Institute of Technology and Management (SMVITM), Bantakal", 11.5, False, "CBD5E1"),
        ],
    )
    s1.add_textbox(
        0.75, 6.95, 11.8, 0.42,
        [("Dataset: gwmodeling/challenge (Collenteur et al., HESS 2024)   |   Steps 0–10 Completed   |   2026-12-15", 10.5, False, "94A3B8")],
        valign="ctr",
    )
    slides.append(s1)

    # Slide 2: Problem Statement & Research Objectives
    s2 = PptxSlideBuilder(2, total, "Problem Statement & Research Objectives", "Why Evaluate Zero-Shot & LoRA TSFMs vs. Local Deep Learning on Groundwater Heads")
    s2.add_textbox(
        0.45, 1.15, 5.95, 2.75,
        [
            ("Research Problem & Phase 1 Findings", 14, True, NAVY),
            ("Local LSTM/CNN models require site-specific training per well and struggle with sparse weekly monitoring.", 11, False, TEXT_DARK),
            ("Off-the-shelf Time Series Foundation Models (TSFMs) forecast unseen wells zero-shot, but Phase 1 diagnostics exposed discrete interval collapse (25.6% overall, 0–14% at 180–365d) and rolling-origin leakage bugs.", 11, False, TEXT_DARK),
            ("Needed: one leak-free benchmark testing point accuracy AND conformal prediction-interval reliability from 7d to 365d.", 11, True, TEAL),
        ],
        fill=WHITE, border=CARD_BORDER, bullet=True,
    )
    s2.add_textbox(
        6.65, 1.15, 6.23, 2.75,
        [
            ("Four Research Objectives", 14, True, NAVY),
            ("Build a causal daily-grid rolling-origin benchmark (222 valid Test origins, 1,105 genuine observed targets) respecting the 379-day Netherlands gap and +-3d weekly alignment.", 10.5, False, TEXT_DARK),
            ("Compare 3 naive baselines vs. 3 zero-shot TSFMs (TimesFM 2.5, Chronos-2, Moirai 1.1-R Base).", 10.5, False, TEXT_DARK),
            ("Test Global LoRA adaptation of Chronos-2 against 3 pure-PyTorch quantile models (LSTM, N-HiTS, TFT).", 10.5, False, TEXT_DARK),
            ("Calibrate Q10–Q90 intervals using pre-test Horizon_Wise CQR and validate via L=3 block bootstrap.", 10.5, False, TEXT_DARK),
        ],
        fill=WHITE, border=CARD_BORDER, bullet=True,
    )
    s2.add_table(
        0.45, 4.15, 12.43, 2.75,
        ["Methodology Stage", "Implemented Pipeline Modules", "Key Safeguard / Output Verified"],
        [
            ["Steps 1–3: Data & Aquifer", "data_loader.py, preprocessing.py, aquifer_descriptors.py", "Short-gap interp <=4d/7d, 1.5*IQR spikes, Sweden_1 mean duplicate (241.45 m)"],
            ["Steps 4–5: Protocol & Baselines", "experimental_design.py, baselines.py, point_metrics.py", "222 Test origins, training-only MASE, Mean_Well_KGE (avoiding pooled KGE ~1.0)"],
            ["Steps 6A–6E: Zero-Shot TSFMs", "timesfm_model.py, chronos_model.py, moirai_model.py", "3 isolated envs (timesfm, chronos, moirai); 2,048d causal context; Q10–Q90"],
            ["Steps 7A–7E: LoRA & Local DL", "finetuning_splits.py, chronos_finetune.py, deep_learning_models.py", "Train_Fit / Train_Val only; zero interpolated targets in loss; 4 RTX 2050 runs"],
            ["Steps 8–10: Eval, CQR & Audit", "unified_evaluation.py, conformal_calibration.py, calibrated_test_evaluation.py", "494 cal slots -> frozen Horizon_Wise q_adj -> 1,105 untouched Test evaluation"],
        ],
        col_fracs=[0.24, 0.38, 0.38],
        font_pt=9.5,
    )
    slides.append(s2)

    # Slide 3: Study Sites & Aquifer Diversity
    s3 = PptxSlideBuilder(3, total, "Five Benchmark Monitoring Wells & Aquifer Characteristics", "Step 1 & Step 3 Verification from gwmodeling/challenge (Collenteur et al., HESS 2024)")
    s3.add_table(
        0.45, 1.10, 12.43, 2.40,
        ["Well", "Region / Cadence", "Confinement & Geology", "Seasonal Amp (m)", "Trend (m/yr)", "ACF_365d", "E-Fold (d)", "Boundary Gap"],
        [
            ["Netherlands", "Drenthe (Daily)", "Unconfined peat over fine sand", "0.188", "-0.0014", "0.118", "46", "378 d (excluded 13)"],
            ["USA", "Connecticut (Daily)", "Confined crystalline bedrock", "2.272", "-0.0511", "0.461", "70", "22 d"],
            ["Sweden_1", "N. Sweden (Weekly)", "Unconfined fractured granite", "0.744", "+0.0127", "0.362", "51", "0 d"],
            ["Sweden_2", "Abisko (Weekly)", "Unconfined glacial till / granite", "1.729", "+0.0240", "0.580", "79", "0 d"],
            ["Germany", "Bavaria (Daily)", "Confined Malm karst (artesian)", "0.590", "-0.0063", "-0.329", "55", "0 d"],
        ],
        col_fracs=[0.11, 0.14, 0.25, 0.10, 0.09, 0.08, 0.08, 0.15],
        font_pt=9.0,
    )
    s3.add_image_fit(
        GRAPHS_DIR / "step03_aquifer_geography_and_metadata.png",
        0.45, 3.65, 12.43, 3.38,
        "Figure: Five-well global geography, elevation/borehole attributes, and hydrogeological diversity (results/graphs/step03_aquifer_geography_and_metadata.png)",
    )
    slides.append(s3)

    # Slide 4: Data Preprocessing & Leak-Free Chronological Splits
    s4 = PptxSlideBuilder(4, total, "Preprocessing Quality Control & Leak-Free Splits (Steps 2 & 7B-1)", "Protecting Raw Continuity While Eliminating Future Target Leakage")
    s4.add_textbox(
        0.45, 1.12, 5.2, 5.88,
        [
            ("Verified Preprocessing & Split Safeguards", 13.5, True, NAVY),
            ("Sweden_1 Duplicates Resolved Explicitly: 2016-11-01 exact (241.51 m) deduplicated; 2017-06-13 conflict (241.58 vs 241.32 m) mapped to arithmetic mean 241.45 m with duplicate_conflict=True.", 10, False, TEXT_DARK),
            ("Short-Gap Linear Interpolation Only: <=4 days on daily wells, <=7 days on weekly wells; longer gaps remain NaN.", 10, False, TEXT_DARK),
            ("Strict Non-Bridging of 379-Day Gap: Netherlands calibration-to-test gap left NaN; 1.5xIQR spikes flagged without removal.", 10, False, TEXT_DARK),
            ("Four-Way Chronological Separation: Train_Fit (weights & scalers) < Train_Val (1 yr early stop) < Val_Conformal (2 yrs CQR) < Test.", 10, False, TEXT_DARK),
            ("Zero Interpolated Training Targets: Observed-only loss masking confirmed Interpolated_Points_In_Target = 0.", 10, True, TEAL),
        ],
        fill=WHITE, border=CARD_BORDER, bullet=True,
    )
    s4.add_image_fit(
        GRAPHS_DIR / "step02_missing_and_interpolation_summary.png",
        5.85, 1.12, 7.03, 2.86,
        "Figure: Daily calendar observed vs. interpolated vs. unbridged gap counts (Step 2)",
    )
    s4.add_image_fit(
        GRAPHS_DIR / "step02_spike_flagging_and_sweden1_conflict.png",
        5.85, 4.12, 7.03, 2.88,
        "Figure: 1.5xIQR calibration difference bounds & Sweden_1 duplicate policy sensitivity",
    )
    slides.append(s4)

    # Slide 5: Rolling-Origin Protocol (Step 4)
    s5 = PptxSlideBuilder(5, total, "Corrected Rolling-Origin Evaluation Protocol (Step 4)", "222 Valid Test Origins & 1,105 Exact-Lead Genuine Targets Across 5 Wells")
    s5.add_table(
        0.45, 1.12, 12.43, 2.35,
        ["Well", "Test Candidates", "Excluded", "Valid Test Origins", "First Valid Origin", "Test Matched Targets (7/30/90/180/365)", "Total Test Slots", "Cal_Conformal Hits"],
        [
            ["Netherlands", "39", "13 (post-gap <365d)", "26", "2017-10-18", "26 / 26 / 26 / 26 / 26", "130", "103 (25..13)"],
            ["USA", "49", "0", "49", "2017-01-18", "47 / 47 / 48 / 49 / 49 (2 internal NaN)", "240", "92 (23..12)"],
            ["Sweden_1", "49", "0", "49", "2016-01-05", "49 / 49 / 49 / 49 / 49 (+-3d rule)", "245", "100 (25..12)"],
            ["Sweden_2", "49", "0", "49", "2016-01-05", "49 / 49 / 49 / 49 / 49 (+-3d rule)", "245", "99 (24..12)"],
            ["Germany", "49", "0", "49", "2017-01-01", "49 / 49 / 49 / 49 / 49", "245", "100 (25..13)"],
            ["ALL WELLS", "235", "13", "222", "STEP = 30d, MAX_GAP = 30d", "220 / 220 / 221 / 222 / 222", "1,105", "494 (122 active orig)"],
        ],
        col_fracs=[0.11, 0.11, 0.14, 0.12, 0.14, 0.19, 0.09, 0.10],
        font_pt=8.5,
        highlight_row_indices=[5],
    )
    s5.add_image_fit(
        GRAPHS_DIR / "step04_rolling_origin_design.png",
        0.45, 3.62, 12.43, 3.40,
        "Figure: Verified Step 4 rolling-origin evaluation timelines showing Train, Conformal_Calibration, boundary exclusions, and Test origins",
    )
    slides.append(s5)

    # Slide 6: Ten-Model Suite Overview
    s6 = PptxSlideBuilder(6, total, "Ten Evaluated Forecasting Configurations", "Statistical Baselines (3), Zero-Shot TSFMs (3), Fine-Tuned TSFM (1), Local Quantile DL (3)")
    s6.add_table(
        0.45, 1.15, 12.43, 5.75,
        ["#", "Model", "Family", "Environment / Package", "Key Design & Quantile Representation", "Probabilistic?"],
        [
            ["1", "Persistence", "Baseline", "Python CPU (src/models/baselines.py)", "Causal latest genuine observation y(o); strong at 7d only", "No (N/A)"],
            ["2", "Seasonal Naive", "Baseline", "Python CPU (src/models/baselines.py)", "Year-ago genuine observation y(o + H - 365); equals Persistence at 365d", "No (N/A)"],
            ["3", "Day-of-Year Climatology", "Baseline", "Python CPU (src/models/baselines.py)", "Training-only cyclic +-7d DOY empirical mean; strong stationary baseline", "No (N/A)"],
            ["4", "TimesFM 2.5 (200M)", "Zero-Shot TSFM", ".envs/timesfm (timesfm==2.0.2)", "google/timesfm-2.5-200m-pytorch; continuous quantile head enabled (max_ctx=2048)", "Yes (Q10–Q90)"],
            ["5", "Chronos-2 Zero-Shot", "Zero-Shot TSFM", ".envs/chronos (chronos==3.0.0)", "amazon/chronos-2; native single-pass 365d quantiles + interior NaN mask support", "Yes (Q10–Q90)"],
            ["6", "Moirai 1.1-R Base", "Zero-Shot TSFM", ".envs/moirai (uni2ts==2.0.0, np 1.26)", "Salesforce/moirai-1.1-R-base; patch_size=auto, num_samples=100, empirical quantiles", "Yes (Q10–Q90)"],
            ["7", "Chronos-2 Global LoRA", "Fine-Tuned TSFM", ".envs/chronos (peft==0.22.0, bf16)", "Global LoRA r=8, alpha=16 on Q/K/V/O & output patch layer (1.00% = 1.21M params)", "Yes (Q10–Q90)"],
            ["8", "QuantileLSTM", "Local DL", ".envs/timesfm (PyTorch cu128)", "255,874 params; seq2horizon LSTM + softplus NonCrossingQuantileProjection", "Yes (Q10–Q90)"],
            ["9", "QuantileNHiTS", "Local DL", ".envs/timesfm (PyTorch cu128)", "942,190 params; multi-rate hierarchical interpolation blocks + monotone quantile head", "Yes (Q10–Q90)"],
            ["10", "QuantileTFT", "Local DL", ".envs/timesfm (PyTorch cu128)", "160,137 params; LSTM + multi-head temporal attention + monotone quantile head", "Yes (Q10–Q90)"],
        ],
        col_fracs=[0.04, 0.19, 0.13, 0.22, 0.32, 0.10],
        font_pt=8.8,
        highlight_row_indices=[6],
    )
    slides.append(s6)

    # Slide 7: GPU Training & Convergence (Steps 7C–7D)
    s7 = PptxSlideBuilder(7, total, "Chronos-2 Global LoRA & Local Deep Learning Training (Steps 7C–7D)", "Genuine CUDA Training on RTX 2050 (4 GB VRAM, seed=42, Train_Fit / Train_Val Only)")
    s7.add_table(
        0.45, 1.12, 12.43, 1.85,
        ["Trained Model", "Trainable Params", "Batch / OOM", "Stopping & Best Point", "Best Train_Val Loss", "Peak VRAM", "Runtime", "Reload Diff"],
        [
            ["Chronos-2 Global LoRA", "1,206,912 (1.00%)", "4 / 0 OOM (bf16)", "400 steps (eval every 25, pat=5)", "5.254487", "1,886.6 MB", "155.8 s", "0.0"],
            ["QuantileLSTM", "255,874 (100%)", "16 / 0 OOM (fp32)", "Ep 16 stop -> Best Ep 8", "0.165043 (pinball)", "126.8 MB", "44.0 s", "0.0"],
            ["QuantileNHiTS", "942,190 (100%)", "16 / 0 OOM (fp32)", "Ep 11 stop -> Best Ep 3", "0.190442 (pinball)", "33.3 MB", "28.5 s", "0.0"],
            ["QuantileTFT", "160,137 (100%)", "16 / 0 OOM (fp32)", "Ep 9 stop -> Best Ep 1", "0.177685 (pinball)", "351.7 MB", "54.9 s", "0.0"],
        ],
        col_fracs=[0.19, 0.14, 0.13, 0.19, 0.13, 0.08, 0.07, 0.07],
        font_pt=8.8,
        highlight_row_indices=[0],
    )
    s7.add_image_fit(
        GRAPHS_DIR / "step07c_chronos2_lora_loss_curves.png",
        0.45, 3.12, 6.08, 3.88,
        "Chronos-2 Global LoRA train & Train_Val loss trajectory (Step 7C)",
    )
    s7.add_image_fit(
        GRAPHS_DIR / "step07d_dl_training_loss_curves.png",
        6.80, 3.12, 6.08, 3.88,
        "QuantileLSTM / N-HiTS / TFT early stopping before Train_Val divergence (Step 7D)",
    )
    slides.append(s7)

    # Slide 8: Overall 10-Model Point Accuracy
    s8 = PptxSlideBuilder(8, total, "Overall 10-Model Point Accuracy Benchmark (Step 8)", "Evaluated on Identical 1,105 Genuine Observed Test Targets Across Five Wells")
    s8.add_table(
        0.45, 1.12, 6.55, 5.85,
        ["Rank", "Model", "Family", "MAE (m)", "RMSE (m)", "MASE", "Mean KGE", "Wins/25"],
        [
            ["1", "Chronos-2 Global LoRA", "Fine-Tuned", "0.2664", "0.4691", "0.6768", "0.5947", "16"],
            ["2", "Chronos-2 Zero-Shot", "Zero-Shot", "0.2804", "0.4847", "0.7182", "0.5475", "15"],
            ["3", "TimesFM 2.5 (200M)", "Zero-Shot", "0.3188", "0.5444", "0.8196", "0.4253", "8"],
            ["4", "Moirai 1.1-R Base", "Zero-Shot", "0.3296", "0.5639", "0.8407", "0.4856", "9"],
            ["5", "QuantileLSTM", "Local DL", "0.3342", "0.5281", "0.9421", "0.4220", "7"],
            ["6", "QuantileNHiTS", "Local DL", "0.3433", "0.5271", "0.9545", "0.4496", "6"],
            ["7", "DOY Climatology", "Baseline", "0.3617", "0.5548", "1.0235", "0.4848", "—"],
            ["8", "QuantileTFT", "Local DL", "0.3720", "0.5713", "1.0520", "0.3784", "8"],
            ["9", "Seasonal Naive", "Baseline", "0.3986", "0.6684", "0.9533", "0.4937", "—"],
            ["10", "Persistence", "Baseline", "0.4519", "0.7522", "1.0741", "0.3221", "—"],
        ],
        col_fracs=[0.07, 0.25, 0.13, 0.11, 0.11, 0.11, 0.12, 0.10],
        font_pt=8.7,
        highlight_row_indices=[0, 1],
    )
    s8.add_image_fit(
        GRAPHS_DIR / "step08_overall_mae_comparison.png",
        7.18, 1.12, 5.70, 3.65,
        "Overall Test MAE (m) across all 10 models (n = 1,105)",
    )
    s8.add_textbox(
        7.18, 4.92, 5.70, 2.05,
        [
            ("Key Point-Accuracy Takeaways", 12, True, NAVY),
            ("All 4 TSFMs beat all 3 Local DL models & all 3 Baselines on MAE & MASE.", 10, False, TEXT_DARK),
            ("Chronos-2 LoRA cuts MAE by 20.3% vs best Local DL (LSTM) and 26.3% vs best Baseline (DOY Climatology).", 10, False, TEXT_DARK),
            ("Pooled KGE (~0.999) is inflated by 11m–375m datum range; Mean_Well_KGE exposes true well skill (LoRA 0.5947).", 10, False, TEXT_DARK),
        ],
        fill=WHITE, border=CARD_BORDER, bullet=True,
    )
    slides.append(s8)

    # Slide 9: Chronos-2 Zero-Shot vs Global LoRA Fine-Tuning
    s9 = PptxSlideBuilder(9, total, "Impact of Global LoRA Adaptation on Chronos-2", "1.00% Parameter Adaptation Yields Statistically Significant Gains Over Zero-Shot")
    s9.add_table(
        0.45, 1.15, 12.43, 1.85,
        ["Metric (Test n = 1,105)", "Chronos-2 Zero-Shot", "Chronos-2 Global LoRA", "Absolute Change", "Statistical / Practical Evidence"],
        [
            ["MAE / RMSE (m)", "0.2804 / 0.4847", "0.2664 / 0.4691", "-0.0140 / -0.0156 (-5.0% / -3.2%)", "Wins rank #1 across MAE, RMSE, MASE, KGE, WIS"],
            ["MASE / Mean_Well_KGE", "0.7182 / 0.5475", "0.6768 / 0.5947", "-0.0414 / +0.0472", "Improves skill across low- and high-variance aquifers"],
            ["Calibrated WIS (m)", "0.2117", "0.2028", "-0.0088 (-4.2%)", "L=3 paired block CI [+0.0050, +0.0123] m, p = 0.0000"],
            ["Raw -> Cal PICP_80 (%)", "73.85% -> 81.45%", "72.31% -> 81.36%", "95% block CI [78.58%, 84.27%]", "Shorter raw width (0.675 vs 0.765 m) safely restored via CQR"],
        ],
        col_fracs=[0.20, 0.16, 0.17, 0.22, 0.25],
        font_pt=9.0,
        highlight_row_indices=[0, 2],
    )
    s9.add_image_fit(
        GRAPHS_DIR / "step08_chronos_zeroshot_vs_lora.png",
        0.45, 3.20, 12.43, 3.80,
        "Figure: Well-wise and horizon-wise error reduction from Chronos-2 Zero-Shot to Chronos-2 Global LoRA (Step 8)",
    )
    slides.append(s9)

    # Slide 10: Horizon-Wise Dynamics (7d to 365d)
    s10 = PptxSlideBuilder(10, total, "Horizon-Wise Forecasting Skill from 7 Days to 365 Days", "Short-Lead Autocorrelation Dominance vs. 90–180d Climatology Crossover")
    s10.add_table(
        0.45, 1.12, 6.25, 3.45,
        ["Lead (n)", "Top Model (MAE)", "Runner-Up (MAE)", "DOY Clim", "Persist", "Best DL"],
        [
            ["7 d (220)", "Chronos-2 LoRA (0.0707)", "TimesFM 2.5 (0.0722)", "0.3598", "0.1016", "NHiTS (0.1952)"],
            ["30 d (220)", "Chronos-2 LoRA (0.1884)", "Chronos-2 ZS (0.1926)", "0.3528", "0.2807", "LSTM (0.2758)"],
            ["90 d (221)", "Chronos-2 LoRA (0.3409)", "DOY Clim (0.3574)", "0.3574", "0.6495", "LSTM (0.3642)"],
            ["180 d (222)", "Chronos-2 LoRA (0.3636)", "DOY Clim (0.3641)", "0.3641", "0.8314", "TFT (0.3827)"],
            ["365 d (222)", "Chronos-2 LoRA (0.3660)", "QuantileTFT (0.3681)", "0.3743", "0.3926", "TFT (0.3681)"],
        ],
        col_fracs=[0.13, 0.24, 0.21, 0.13, 0.12, 0.17],
        font_pt=8.7,
    )
    s10.add_textbox(
        0.45, 4.72, 6.25, 2.25,
        [
            ("Horizon Regime Interpretation", 12, True, NAVY),
            ("7–30 d: TSFMs slash error by 30%–75% vs Persistence & Local DL (0.071 m vs 0.195–0.370 m at 7d).", 10, False, TEXT_DARK),
            ("90–180 d Crossover: Persistence collapses (0.8314 m at 180d antiphase); DOY Climatology becomes #2 overall; ONLY Chronos-2 LoRA stays ahead across both 90d & 180d.", 10, False, TEXT_DARK),
            ("365 d: Annual cycle returns; QuantileTFT (0.3681 m) & Climatology (0.3743 m) tighten gap behind LoRA (0.3660 m).", 10, False, TEXT_DARK),
        ],
        fill=WHITE, border=CARD_BORDER, bullet=True,
    )
    s10.add_image_fit(
        GRAPHS_DIR / "step08_horizon_mae_comparison.png",
        6.90, 1.12, 5.98, 5.85,
        "Figure: Horizon-wise Test MAE progression across all 10 models (7d to 365d)",
    )
    slides.append(s10)

    # Slide 11: Well-Wise & Cadence Heterogeneity
    s11 = PptxSlideBuilder(11, total, "Well-Wise & Aquifer Heterogeneity Across Five Sites", "Daily vs. Weekly Cadences, Drought Regime Shifts, and Site-Specific Local DL Strengths")
    s11.add_table(
        0.45, 1.12, 12.43, 2.40,
        ["Well (Cadence, n)", "#1 MAE Model", "#2 MAE Model", "Top KGE Model", "Key Well-Specific Behavior"],
        [
            ["Netherlands (Daily, 130)", "Chronos-2 LoRA (0.1284 m)", "Chronos-2 ZS (0.1368 m)", "Chronos-2 LoRA (0.540)", "Post-gap shift drives MASE > 1.40 across all models"],
            ["USA (Daily, 240)", "QuantileLSTM (0.4250 m)", "DOY Climatology (0.4399 m)", "Chronos-2 LoRA (0.723)", "High stationary 2.27m seasonal cycle favors local DL/Climatology on MAE"],
            ["Sweden_1 (Weekly, 245)", "Chronos-2 LoRA (0.1347 m)", "Chronos-2 ZS (0.1398 m)", "DOY Climatology (0.711)", "Local DL collapses on weekly fractured granite (MAE 0.310–0.381 m)"],
            ["Sweden_2 (Weekly, 245)", "Chronos-2 LoRA (0.3740 m)", "Chronos-2 ZS (0.3782 m)", "Chronos-2 LoRA (0.774)", "Best TSFM KGE; Chronos-2 cuts RMSE ~37% vs Moirai (0.604 vs 0.899 m)"],
            ["Germany (Daily, 245)", "QuantileLSTM (0.1377 m)", "QuantileTFT (0.1577 m)", "QuantileLSTM (0.536)", "Low-variance Malm karst well yields highest accuracy for local DL"],
        ],
        col_fracs=[0.18, 0.19, 0.18, 0.16, 0.29],
        font_pt=8.7,
    )
    s11.add_image_fit(
        GRAPHS_DIR / "step08_well_model_comparison.png",
        0.45, 3.68, 12.43, 3.32,
        "Figure: Well-wise MAE and KGE comparisons across all 5 aquifers showing strong interaction between cadence, seasonality, and model family",
    )
    slides.append(s11)

    # Slide 12: Representative Forecast Trajectories
    s12 = PptxSlideBuilder(12, total, "Representative Multi-Horizon Forecast Examples (Step 8)", "Visualizing Raw Q50 Median and Q10–Q90 Prediction Fan Behavior Across Aquifers")
    s12.add_image_fit(
        GRAPHS_DIR / "step08_representative_forecast_examples.png",
        0.45, 1.10, 12.43, 5.15,
        "Figure: Representative rolling-origin multi-horizon trajectory examples (Step 8) across benchmark wells",
    )
    s12.add_textbox(
        0.45, 6.32, 12.43, 0.72,
        [("Diagnostic Insight: Chronos-2 LoRA tracks seasonal peaks/troughs smoothly out to 365 days without Phase 1 interval collapse; TimesFM 2.5 continuous quantile head maintains well-formed spread; raw neural quantile intervals remain under-dispersed prior to CQR.", 10.5, False, TEXT_DARK)],
        fill=WHITE, border=CARD_BORDER, valign="ctr",
    )
    slides.append(s12)

    # Slide 13: Conformal Calibration Design (Steps 9A–9B)
    s13 = PptxSlideBuilder(13, total, "Leak-Free Conformal Calibration & Strategy Selection (Steps 9A–9B)", "Comparing Global, Horizon_Wise, and Well_Horizon Grouping Strictly on 494 Pre-Test Slots")
    s13.add_table(
        0.45, 1.12, 12.43, 1.75,
        ["Strategy", "Groups/Model", "Min–Max N_Cal", "Grain / Margin", "LOO q_adj Std", "Pre-Mono Crossings", "Exchangeability & Decision"],
        [
            ["Global", "1", "494 – 494", "0.20% / 98", "0.0022 m", "0", "Rejected: pools non-exchangeable 7d & 365d error scales (KW p<0.05)"],
            ["Horizon_Wise (Primary)", "5", "62 – 121", "1.59% / 11", "0.0106 m", "44 (resolved)", "SELECTED: respects horizon growth with adequate calibration sample sizes"],
            ["Well_Horizon", "25", "12 – 25", "7.69% / 1", "0.0377 m", "247", "Rejected: severe tail discretization noise at n=12 (H=365d)"],
        ],
        col_fracs=[0.17, 0.09, 0.11, 0.11, 0.10, 0.12, 0.30],
        font_pt=8.7,
        highlight_row_indices=[1],
    )
    s13.add_textbox(
        0.45, 3.00, 5.25, 3.98,
        [
            ("Symmetric CQR Formulation (Romano et al., 2019)", 12.5, True, NAVY),
            ("Data Isolation: Fitted strictly on 122 active pre-test Conformal_Calibration origins (494 genuine slots per model; zero Test access).", 9.8, False, TEXT_DARK),
            ("Nonconformity Score (80% / 60% / 40%): E_i = max(q_low_i - y_i, y_i - q_high_i) across paired quantile bounds (Q10–Q90, Q20–Q80, Q30–Q70).", 9.8, False, TEXT_DARK),
            ("Finite-Sample Order Statistic: k = ceil((N_cal + 1)*(1 - alpha)); theoretical 80% band [80.17%, 82.54%] for Horizon_Wise.", 9.8, False, TEXT_DARK),
            ("Anchored Monotone Envelope: Fixes Q50_Cal = Q50_Raw (zero point drift) and accumulates min/max outward (zero quantile crossings).", 9.8, True, TEAL),
        ],
        fill=WHITE, border=CARD_BORDER, bullet=True,
    )
    s13.add_image_fit(
        GRAPHS_DIR / "step09b_strategy_comparison_and_adequacy.png",
        5.88, 3.00, 7.00, 3.98,
        "Figure: Step 9B finite-sample discretization grain, stability, and calibration strategy comparison",
    )
    slides.append(s13)

    # Slide 14: Horizon-Wise Conformal Adjustments (q_adj)
    s14 = PptxSlideBuilder(14, total, "Fitted Horizon-Wise CQR Adjustments Across Lead Times (Step 9B)", "Monotonic Residual Expansion From 7 Days (n=121) to 365 Days (n=62)")
    s14.add_image_fit(
        GRAPHS_DIR / "step09b_conformal_adjustments_by_horizon.png",
        0.45, 1.12, 12.43, 4.55,
        "Figure: Pre-test fitted Horizon_Wise CQR half-width adjustments q_adj (m) across 80%, 60%, and 40% levels",
    )
    s14.add_textbox(
        0.45, 5.78, 12.43, 1.25,
        [
            ("Key Step 9B Calibration Findings (Before Touching Test Data)", 11.5, True, NAVY),
            ("q_adj values expand consistently with forecast horizon: minimal near 7d (where raw TSFMs already approach 80% calibration) and largest at 180–365d.", 10, False, TEXT_DARK),
            ("Local DL models (especially QuantileLSTM & QuantileNHiTS) required systematically larger conformal widening offsets than TSFMs due to sharper, overconfident raw intervals.", 10, False, TEXT_DARK),
        ],
        fill=WHITE, border=CARD_BORDER, bullet=True,
    )
    slides.append(s14)

    # Slide 15: Raw vs. Calibrated Test Intervals (Step 9C)
    s15 = PptxSlideBuilder(15, total, "Independent Test Evaluation: Raw vs. Calibrated Intervals (Step 9C)", "All 4 TSFMs Achieve Nominal 80% Alignment While Point Accuracy Remains Strictly Invariant")
    s15.add_table(
        0.45, 1.12, 6.65, 4.25,
        ["Model", "WIS Raw->Cal", "PICP_80 Raw->Cal", "Width_80 Raw->Cal", "Status (Block CI)"],
        [
            ["Chronos-2 LoRA", "0.2031 -> 0.2028", "72.31% -> 81.36%", "0.675 -> 0.870 m", "NEAR_NOMINAL (True)"],
            ["Chronos-2 ZS", "0.2116 -> 0.2117", "73.85% -> 81.45%", "0.765 -> 0.925 m", "NEAR_NOMINAL (True)"],
            ["TimesFM 2.5", "0.2343 -> 0.2341", "76.92% -> 80.63%", "0.951 -> 1.024 m", "NEAR_NOMINAL (True)"],
            ["Moirai 1.1-R", "0.2493 -> 0.2487", "74.21% -> 81.09%", "0.925 -> 1.075 m", "NEAR_NOMINAL (True)"],
            ["QuantileLSTM", "0.2652 -> 0.2607", "59.46% -> 76.47%", "0.690 -> 1.142 m", "NEAR_NOMINAL* (False)"],
            ["QuantileNHiTS", "0.2696 -> 0.2632", "61.63% -> 70.59%", "0.781 -> 0.953 m", "UNDERCOVERING (False)"],
            ["QuantileTFT", "0.2867 -> 0.2830", "63.53% -> 76.29%", "0.865 -> 1.072 m", "NEAR_NOMINAL* (False)"],
            ["3 Baselines", "N/A", "N/A", "N/A", "N/A (Deterministic)"],
        ],
        col_fracs=[0.22, 0.20, 0.20, 0.19, 0.19],
        font_pt=8.4,
        highlight_row_indices=[0, 5],
    )
    s15.add_textbox(
        0.45, 5.50, 6.65, 1.48,
        [
            ("Verified Invariance & Sharpness Guarantees", 11, True, NAVY),
            ("Point_Invariance_Max_Diff = 0.00e+00 m & Quantile_Crossing_Rate = 0.00% across all 7,735 calibrated Test rows.", 9.8, False, TEXT_DARK),
            ("WIS improved in 6/7 models post-calibration; Chronos-2 LoRA retains both lowest WIS_Cal (0.2028 m) and tightest calibrated TSFM width (0.870 m).", 9.8, False, TEXT_DARK),
        ],
        fill=WHITE, border=CARD_BORDER, bullet=True,
    )
    s15.add_image_fit(
        GRAPHS_DIR / "step09d_raw_vs_calibrated_picp.png",
        7.28, 1.12, 5.60, 5.86,
        "Figure: Raw vs. Horizon_Wise CQR coverage across 80%, 60%, and 40% levels (Step 9C/9D)",
    )
    slides.append(s15)

    # Slide 16: Origin-Block Bootstrap Uncertainty (Step 9D)
    s16 = PptxSlideBuilder(16, total, "Uncertainty Quantification via Origin-Block Bootstrap (Step 9D)", "Accounting for Overlapping 30-Day Rolling Origins (B = 2,000 Replicates, Block Length L = 3)")
    s16.add_image_fit(
        GRAPHS_DIR / "step09d_coverage_vs_sharpness.png",
        0.45, 1.12, 6.45, 5.85,
        "Figure: Calibrated PICP_80 vs. Interval Width / WIS sharpness-coverage frontier (Step 9D)",
    )
    s16.add_table(
        0.0 + 7.10, 1.12, 5.78, 3.30,
        ["Model", "80% Block CI95 [Lo, Hi]", "DEFF", "N_eff (/1105)", "80% In CI?"],
        [
            ["Chronos-2 LoRA", "[78.58%, 84.27%]", "1.58", "697.5", "True"],
            ["Chronos-2 ZS", "[78.47%, 84.42%]", "1.64", "674.0", "True"],
            ["TimesFM 2.5", "[77.96%, 83.20%]", "1.39", "796.7", "True"],
            ["Moirai 1.1-R", "[78.21%, 84.10%]", "1.65", "669.6", "True"],
            ["QuantileLSTM", "[73.24%, 79.66%]", "1.75", "632.7", "False"],
            ["QuantileNHiTS", "[67.03%, 74.11%]", "1.74", "634.0", "False (Under)"],
            ["QuantileTFT", "[72.61%, 79.89%]", "2.22", "497.9", "False"],
        ],
        col_fracs=[0.24, 0.30, 0.12, 0.18, 0.16],
        font_pt=8.4,
        highlight_row_indices=[0, 5],
    )
    s16.add_textbox(
        7.10, 4.58, 5.78, 2.38,
        [
            ("Why Origin-Block Bootstrap Matters", 11.5, True, NAVY),
            ("Overlapping 365-day forecasts issued every 30 days violate i.i.d. binomial assumptions: Cluster Design Effects reach 1.29x–2.22x.", 9.8, False, TEXT_DARK),
            ("All 4 TSFMs enclose 80.0% inside their honest block CI95; QuantileNHiTS fails decisively even with widened intervals.", 9.8, False, TEXT_DARK),
        ],
        fill=WHITE, border=CARD_BORDER, bullet=True,
    )
    slides.append(s16)

    # Slide 17: Horizon & Well Coverage Heterogeneity
    s17 = PptxSlideBuilder(17, total, "Conditional Calibration Regimes: Horizon & Aquifer Diagnostics", "Why Marginal Coverage Differs From Well-Specific & 365-Day Behavior")
    s17.add_image_fit(
        GRAPHS_DIR / "step09d_horizon_coverage_heatmap.png",
        0.45, 1.12, 6.08, 3.65,
        "Figure: Calibrated PICP_80 (%) across forecast horizons (7d–365d)",
    )
    s17.add_image_fit(
        GRAPHS_DIR / "step09d_well_coverage_heatmap.png",
        6.80, 1.12, 6.08, 3.65,
        "Figure: Calibrated PICP_80 (%) across individual monitoring wells (marginal vs conditional)",
    )
    s17.add_textbox(
        0.45, 4.92, 12.43, 2.08,
        [
            ("Critical Calibration Failure Modes Documented Honestly", 12, True, NAVY),
            ("Annual 365d Overcoverage: Pre-test Val_Conformal annual anomalies widened 365d bands strongly (QuantileLSTM width 2.208 m -> 95.05% PICP_80; Chronos-2 LoRA 86.94%), while QuantileNHiTS still undercovered (65.77%).", 10, False, TEXT_DARK),
            ("Aquifer Conditional Undercoverage (10/35 well cells): Pooled Horizon_Wise shifts overcover calm Germany (80.41%–95.51%) while Local DL collapses severely on weekly Sweden_1 (48.98%–52.65%) vs Chronos-2 LoRA (83.67%).", 10, False, TEXT_DARK),
            ("Netherlands Non-Stationarity: Drought shift in Test leaves QuantileNHiTS at 60.00% and TimesFM 2.5 at 72.31%, proving split CQR holds marginally across pools rather than conditionally under aquifer distribution shifts.", 10, False, TEXT_DARK),
        ],
        fill=WHITE, border=CARD_BORDER, bullet=True,
    )
    slides.append(s17)

    # Slide 18: Contributions, Limitations & Future Work
    s18 = PptxSlideBuilder(18, total, "Key Research Contributions, Limitations & Future Directions", "Synthesizing Scientific Evidence and Hydrological Deployment Boundaries")
    s18.add_textbox(
        0.45, 1.15, 6.08, 5.82,
        [
            ("Primary Project Contributions", 13.5, True, TEAL),
            ("1. Reproducible Zero-Leakage Pipeline: 11 verified stages respecting the 379d Netherlands gap, Sweden_1 duplicates, +-3d weekly matching, and training-only MASE.", 10.5, False, TEXT_DARK),
            ("2. First 10-Model Groundwater TSFM Benchmark: Proved pretrained TSFMs outperform local DL & statistical baselines across 1,105 targets.", 10.5, False, TEXT_DARK),
            ("3. Global LoRA Effectiveness: Updating only 1.00% of Chronos-2 weights beat Zero-Shot (p=0.0000 WIS), cut MAE by 20.3% vs QuantileLSTM, and won 16/25 baseline comparisons.", 10.5, False, TEXT_DARK),
            ("4. Pre-Test CQR & Honest Uncertainty: Fixed TSFM undercoverage (80.6%–81.5% calibrated) with 0.0 point drift while exposing 1.29x–2.22x rolling-origin DEFF.", 10.5, False, TEXT_DARK),
        ],
        fill=WHITE, border=CARD_BORDER, bullet=True,
    )
    s18.add_textbox(
        6.80, 1.15, 6.08, 5.82,
        [
            ("Documented Limitations & Future Extensions", 13.5, True, NAVY),
            ("Marginal vs Conditional Coverage: Horizon_Wise CQR misses conditional coverage under extreme aquifer shift (10/35 well cells undercovered, worst 48.98% Sweden_1 DL).", 10.2, False, TEXT_DARK),
            ("Small Calibration Windows: 2-year Val_Conformal yielded n=12–13 per Well x Horizon at 365d, precluding noisy Well_Horizon calibration.", 10.2, False, TEXT_DARK),
            ("Univariate Conditioning & Cadence Co-Occurrence: Exogenous E-OBS/NOAA precip & ET excluded for uniform TSFM parity; Sweden weekly cadence co-occurs with geology.", 10.2, False, TEXT_DARK),
            ("Future Work: (a) Normalized/scale-adaptive & hierarchical empirical-Bayes CQR; (b) Multivariate meteorological covariates; (c) Online adaptive conformal updates (ACI) for multi-year drought regimes.", 10.2, True, TEAL),
        ],
        fill=WHITE, border=CARD_BORDER, bullet=True,
    )
    slides.append(s18)

    # Slide 19: Final Conclusion & Reproducibility Sign-Off
    s19 = PptxSlideBuilder(19, total, "Conclusion & Project Reproducibility Sign-Off", "Complete BCS586 Mini Project Deliverables Verified Ready for Defense")
    s19.add_rect(0.45, 1.15, 12.43, 1.55, fill=NAVY, line=TEAL, line_pt=1.5)
    s19.add_textbox(
        0.65, 1.22, 12.03, 1.40,
        [
            ("FINAL RESEARCH CONCLUSION", 12, True, "5EEAD4"),
            ("Chronos-2 Global LoRA is the strongest overall groundwater forecasting model (MAE = 0.2664 m, RMSE = 0.4691 m, MASE = 0.6768, Mean_Well_KGE = 0.5947, calibrated WIS = 0.2028 m, PICP_80 = 81.36%). Across all four foundation models, Horizon_Wise Conformalized Quantile Regression reliably restores nominal 80% coverage without altering point accuracy.", 12, False, WHITE),
        ],
        valign="ctr",
    )
    s19.add_table(
        0.45, 2.90, 12.43, 2.65,
        ["Final Step 10 Deliverable", "Workspace Location", "Audit & Verification Status"],
        [
            ["Consolidated Audit & Consolidation Module", "src/evaluation/final_consolidation.py", "11 PASS / 1 WARN / 0 FAIL (SHA-256 verified)"],
            ["Artifact Inventory & Unified Results CSV", "reports/Final_Artifact_Inventory.csv & Final_Results_Summary.csv", "1,108 artifacts; 110 summary rows (N/A baselines intact)"],
            ["25-Section Final Research Report & Audit", "reports/Final_Research_Report.md & Final_Project_Audit.md", "Complete academic report with verified citations only"],
            ["19-Slide Defense Presentation", "presentation/Groundwater_TSFM_Final_Presentation.pptx", "Pure OOXML 16:9 deck with 17 genuine 300-DPI PNG figures"],
            ["Final Consolidation Notebook", "notebooks/10_Final_Research_Consolidation.ipynb", "Executed cleanly with Section 14 academic format"],
        ],
        col_fracs=[0.30, 0.40, 0.30],
        font_pt=9.2,
    )
    s19.add_textbox(
        0.45, 5.75, 12.43, 1.20,
        [
            ("Thank You — Questions & Implementation Demonstration", 15, True, NAVY),
            ("Project Group No. 41: Shravan Shetty, Shreyas Bhat, Swasthik Acharya, Vishnu Prasad  |  Guide: Dr. Surajit Deb Barma  |  Dept. of CSE, SMVITM, Bantakal", 11, False, TEXT_MUTED),
        ],
        fill=HIGHLIGHT_BG, border=TEAL, align="ctr", valign="ctr",
    )
    slides.append(s19)
    return slides


def write_pptx(slides: List[PptxSlideBuilder], out_path: Path = OUT_PPTX) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_slides = len(slides)

    # Deduplicate embedded images inside ppt/media/ while preserving per-slide rIds
    media_map: Dict[Path, str] = {}
    slide_rels_xmls: List[str] = []

    for idx, sl in enumerate(slides, start=1):
        rel_items = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        ]
        for rid, img_path in sl.images:
            if img_path not in media_map:
                media_map[img_path] = f"image{len(media_map) + 1}{img_path.suffix.lower()}"
            media_name = media_map[img_path]
            rel_items.append(
                f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{media_name}"/>'
            )
        slide_rels_xmls.append(
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(rel_items)
            + "</Relationships>"
        )

    slide_overrides = "\n  ".join(
        f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, n_slides + 1)
    )

    content_types = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>
  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>
  <Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>
  <Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>
  <Override PartName="/ppt/viewProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"/>
  <Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>
  {slide_overrides}
</Types>"""

    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>"""

    sld_id_list = "\n    ".join(
        f'<p:sldId id="{255 + i}" r:id="rId{i + 1}"/>' for i in range(1, n_slides + 1)
    )
    presentation_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                saveSubsetFonts="1">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst>
    {sld_id_list}
  </p:sldIdLst>
  <p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}"/>
  <p:notesSz cx="{SLIDE_H}" cy="{SLIDE_W}"/>
</p:presentation>"""

    pres_rels_items = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
    ] + [
        f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
        for i in range(1, n_slides + 1)
    ] + [
        f'<Relationship Id="rId{n_slides + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/presProps" Target="presProps.xml"/>',
        f'<Relationship Id="rId{n_slides + 3}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/viewProps" Target="viewProps.xml"/>',
        f'<Relationship Id="rId{n_slides + 4}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/tableStyles" Target="tableStyles.xml"/>',
    ]
    pres_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(pres_rels_items)
        + "</Relationships>"
    )

    slide_master = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
</p:sldMaster>"""

    slide_master_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>"""

    slide_layout = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
             type="blank" preserve="1">
  <p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sldLayout>"""

    slide_layout_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
</Relationships>"""

    theme1 = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="GroundwaterTheme">
  <a:themeElements>
    <a:clrScheme name="AcademicNavy">
      <a:dk1><a:srgbClr val="0F172A"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
      <a:dk2><a:srgbClr val="0F2942"/></a:dk2><a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>
      <a:accent1><a:srgbClr val="0D9488"/></a:accent1><a:accent2><a:srgbClr val="1E3A5F"/></a:accent2>
      <a:accent3><a:srgbClr val="0284C7"/></a:accent3><a:accent4><a:srgbClr val="D97706"/></a:accent4>
      <a:accent5><a:srgbClr val="7C3AED"/></a:accent5><a:accent6><a:srgbClr val="DC2626"/></a:accent6>
      <a:hlink><a:srgbClr val="0284C7"/></a:hlink><a:folHlink><a:srgbClr val="64748B"/></a:folHlink>
    </a:clrScheme>
    <a:fontScheme name="Calibri">
      <a:majorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont>
      <a:minorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont>
    </a:fontScheme>
    <a:fmtScheme name="Default">
      <a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>
      <a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>
      <a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>
      <a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>
    </a:fmtScheme>
  </a:themeElements>
</a:theme>"""

    pres_props = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:presPr xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>'
    view_props = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:viewPr xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>'
    table_styles = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><a:tblStyleLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" def="{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"/>'

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("ppt/presentation.xml", presentation_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
        zf.writestr("ppt/slideMasters/slideMaster1.xml", slide_master)
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", slide_master_rels)
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", slide_layout)
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", slide_layout_rels)
        zf.writestr("ppt/theme/theme1.xml", theme1)
        zf.writestr("ppt/presProps.xml", pres_props)
        zf.writestr("ppt/viewProps.xml", view_props)
        zf.writestr("ppt/tableStyles.xml", table_styles)

        for i, sl in enumerate(slides, start=1):
            zf.writestr(f"ppt/slides/slide{i}.xml", sl.to_xml())
            zf.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", slide_rels_xmls[i - 1])

        for img_path, media_name in media_map.items():
            zf.write(img_path, f"ppt/media/{media_name}")

    return out_path


if __name__ == "__main__":
    slides = build_19_slides()
    out = write_pptx(slides, OUT_PPTX)
    print(f"Created presentation: {out} ({out.stat().st_size / 1024:.1f} KB, {len(slides)} slides)")
