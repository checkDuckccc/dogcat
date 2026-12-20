"""生成少量合成图片，用于快速验证训练与推理流程是否跑通。"""

import random
from pathlib import Path

from PIL import Image, ImageDraw


def make_image(kind: str, size: int = 256) -> Image.Image:
    bg = (240, 210, 170) if kind == "cat" else (175, 210, 240)
    noise = tuple(max(0, min(255, c + random.randint(-20, 20))) for c in bg)
    img = Image.new("RGB", (size, size), color=noise)
    draw = ImageDraw.Draw(img)

    margin = random.randint(40, 65)
    if kind == "cat":
        draw.polygon(
            [(size // 2, margin), (size - margin, size - margin), (margin, size - margin)],
            fill=(220, 130, 70),
        )
    else:
        draw.ellipse(
            [margin, margin, size - margin, size - margin],
            fill=(65, 120, 200),
        )
    return img


def main(root: str = "data", train_per_class: int = 12, val_per_class: int = 4) -> None:
    base = Path(root)
    for split, count in (("train", train_per_class), ("val", val_per_class)):
        for kind in ("cat", "dog"):
            out_dir = base / split / kind
            out_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                make_image(kind).save(out_dir / f"{kind}_{i:03d}.jpg")
    print(f"演示数据已生成到: {base.resolve()}")


if __name__ == "__main__":
    main()
