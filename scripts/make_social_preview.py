"""Draw the repository's social preview image (1280 x 640 PNG) from results/*.json.

Usage: python scripts/make_social_preview.py   writes docs/social-preview.png

GitHub has no API for social previews: upload the file once under
Settings > General > Social preview. Needs Pillow 10.1 or newer (in the dev extra).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeAlias

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "social-preview.png"
W, H, PAD = 1280, 640, 80
NAVY, WHITE, SLATE, AMBER = "#0F4C81", "#FFFFFF", "#C9D6E3", "#D3831A"
Font: TypeAlias = ImageFont.FreeTypeFont | ImageFont.ImageFont


def font(size: int, bold: bool = False) -> Font:
    names = (
        ["Inter-SemiBold.otf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["Inter-Regular.otf", "DejaVuSans.ttf"]
    )
    dirs = [
        "/usr/share/fonts/opentype/inter",
        "/usr/share/fonts/truetype/dejavu",
        "/Library/Fonts",
        "",
    ]
    for name in names:
        for base in dirs:
            try:
                return ImageFont.truetype(str(Path(base) / name) if base else name, size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def load(name: str) -> Any:
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def main() -> None:
    tot = load("validate")["totals"]
    auto = load("automutate").values()
    graded, killed = sum(x["graded"] for x in auto), sum(x["killed"] for x in auto)
    facts = [
        (f"{tot['killed']}/{tot['mutants']}", "planted bugs killed"),
        (f"{tot['alternates_accepted']}/{tot['alternates']}", "correct alternates accepted"),
        (f"{killed}/{graded}", "automatic mutants killed"),
    ]
    img = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(img)
    d.rectangle((PAD, PAD, PAD + 96, PAD + 8), fill=AMBER)
    d.text((PAD, PAD + 36), "mle-gauntlet", font=font(84, bold=True), fill=WHITE)
    sub = font(34)
    d.text((PAD, PAD + 150), "ML engineering tasks whose graders must kill", font=sub, fill=SLATE)
    d.text((PAD, PAD + 196), "every planted bug before agents are measured.", font=sub, fill=SLATE)
    small = font(28)
    d.text(
        (PAD, PAD + 262), f"{tot['tasks']} tasks in {tot['camps']} camps", font=small, fill=SLATE
    )
    x = PAD
    for value, label in facts:
        d.text((x, 430), value, font=font(60, bold=True), fill=WHITE)
        d.text((x, 506), label, font=font(26), fill=SLATE)
        x += 380
    foot = font(24)
    d.text((PAD, H - 56), "github.com/aloo7/mle-gauntlet", font=foot, fill=SLATE)
    d.text((W - PAD, H - 56), "Ayush Tiwary", font=foot, fill=SLATE, anchor="ra")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT, optimize=True)
    print(f"wrote {OUT.relative_to(ROOT)} ({W}x{H})")


if __name__ == "__main__":
    main()
