"""One live SAM request for the required CI check, selected by explicit file path."""

from io import BytesIO
import math

from PIL import Image, ImageDraw

from steward.ego.segmenter import Sam3Client, load_config
from steward.perception_services import load


def test_steward_decodes_a_live_sam_detection():
    image = Image.new("RGB", (384, 256), "#e7e0d4")
    draw = ImageDraw.Draw(image)
    draw.ellipse((233, 91, 304, 162), fill="#204d9b")
    draw.ellipse((244, 105, 290, 147), fill="#e7e0d4")
    draw.rounded_rectangle((107, 77, 256, 208), radius=23, fill="#245ab2")
    draw.ellipse((107, 62, 256, 112), fill="#174075", outline="#669cf5", width=7)
    png = BytesIO()
    image.save(png, format="PNG")

    config = load_config()
    prompt = "blue mug"
    detections = Sam3Client(load()[config.service]).segment(png.getvalue(), [prompt], config.threshold)

    assert detections, f"SAM returned no detections for the synthetic {prompt}"
    for label, score, mask in detections:
        assert label == prompt
        assert math.isfinite(score) and config.threshold <= score <= 1
        assert mask.shape == (image.height, image.width)
        assert mask.any() and not mask.all(), "SAM mask must identify part of the image"
