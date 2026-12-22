"""Cut the site's football out of the logo artwork, for hike2vec/brand.py.

    python scripts/logo_ball.py LIGHT.png DARK.png

The artwork is two 3000 x 2000 files with transparent backgrounds: the football between black brackets, and the same
mark with white ones for dark pages. brand.py draws the brackets itself, so only the ball is kept. The two balls are the
same but for the light along the right edge, which is stronger in the dark file. The site uses one ball in both themes,
with that light halfway between the two.

Writes three sizes to hike2vec/images/: ball.webp (640 pixels wide) for the icons, ball-home.webp (200) for the home
page, and ball-site.webp (160) for the logo and everything else down to about 17 pixels. A small ball looks darker than
a big one, so each is brightened, the smallest most. The smallest also gets new laces: the artwork's eight stitches run
together in the top bar, so it has five thicker ones along the same seam. Its edge is shaded a little, because the white
stripes would otherwise run into a white page.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

OUT = Path(__file__).resolve().parents[1] / "hike2vec" / "images"
LEFT, TOP, RIGHT, BOTTOM = 573, 351, 2417, 1648        # the ball in the artwork, in pixels
W, H = RIGHT - LEFT, BOTTOM - TOP
# The seam under the laces, end to end, in pixels from the ball's top left corner.
SEAM = ((300, 548), (426, 490), (514, 448), (606, 408), (704, 372), (806, 338), (910, 308), (1016, 284), (1086, 264))
STITCHES, STITCH_W, STITCH_L, BAR_W = 5, 64, 215, 48
LACE = (.955, .94, .905)


def ball(path: str) -> np.ndarray:
    """The ball alone, cropped to its edges: RGBA from 0 to 1."""
    a = np.asarray(Image.open(path).convert("RGBA")).astype(np.float32) / 255
    parts, _ = ndimage.label(a[..., 3] > .02)
    a[parts != parts[(TOP + BOTTOM) // 2, (LEFT + RIGHT) // 2]] = 0        # drop the brackets
    return a[TOP:BOTTOM, LEFT:RIGHT]


def brighten(a: np.ndarray, by: float) -> np.ndarray:
    """Lift the shadows most and the highlights a little. Every color keeps its hue, so the leather stays brown."""
    light = (a[..., :3] @ np.float32([.3, .59, .11]))[..., None].clip(1e-3)
    return np.dstack([a[..., :3] * light ** -by, a[..., 3]])


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """A wide blur, worked out at a quarter of the size."""
    small = ndimage.gaussian_filter(x[::4, ::4].astype(np.float32), sigma / 4)
    return np.asarray(Image.fromarray(small).resize((W, H), Image.BICUBIC))


def unlace(a: np.ndarray) -> np.ndarray:
    """The same ball without its laces, the gap filled with the color of the leather around it."""
    rgb = a[..., :3]
    white = (rgb.max(-1) - rgb.min(-1) < .17) & (rgb.mean(-1) > .45) & (a[..., 3] > .8)
    parts, _ = ndimage.label(ndimage.binary_opening(white, iterations=2))
    x, y = SEAM[4]
    laces = parts == np.bincount(parts[y - 20:y + 20, x - 20:x + 20].ravel(), minlength=2)[1:].argmax() + 1
    gap = ndimage.binary_dilation(laces, iterations=26)
    leather = ~gap & ~ndimage.binary_dilation(white & ~laces, iterations=20) & (a[..., 3] > .9)
    near = _blur(leather, 70).clip(1e-4)
    fill = np.dstack([_blur(rgb[..., i] * leather, 70) / near for i in range(3)])
    t = ndimage.gaussian_filter(gap.astype(np.float32), 6)[..., None]
    return np.dstack([rgb * (1 - t) + fill * t, a[..., 3]])


def lace(a: np.ndarray) -> np.ndarray:
    """Draw the bigger laces along the seam, with a soft shadow under them."""
    seam = np.polynomial.Polynomial.fit(*np.array(SEAM, float).T, 3)
    layer = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(layer)

    def stroke(pts, w):
        d.line(pts, fill=255, width=w, joint="curve")
        for x, y in (pts[0], pts[-1]):
            d.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=255)

    stroke([(x, float(seam(x))) for x in np.linspace(318, 1072, 40)], BAR_W)
    for k in np.linspace(0, 1, STITCHES):
        x, lean = 352 + 678 * k, np.array([14 + 8 * k, 97])            # the stitches lean a little more to the right
        y, half = float(seam(x)), lean / np.hypot(*lean) * STITCH_L / 2
        stroke([(x - half[0], y - half[1]), (x + half[0], y + half[1])], STITCH_W)
    m = (np.asarray(layer).astype(np.float32) / 255)[..., None]
    shadow = np.roll(_blur(m[..., 0], 12), (12, 4), (0, 1))[..., None]
    shade = np.linspace(1, .95, H, dtype=np.float32)[:, None, None]
    return np.dstack([a[..., :3] * (1 - .55 * shadow) * (1 - m) + np.float32(LACE) * shade * m, a[..., 3]])


def edge(a: np.ndarray, width: float = 30, by: float = .28) -> np.ndarray:
    """Darken the last ``width`` pixels before the edge."""
    depth = ndimage.distance_transform_edt(np.pad(a[..., 3] > .5, 1))[1:-1, 1:-1]
    return np.dstack([a[..., :3] * (1 - by * np.clip(1 - depth / width, 0, 1) ** 1.5)[..., None], a[..., 3]])


def save(a: np.ndarray, width: int, name: str, quality: int):
    im = Image.fromarray((a.clip(0, 1) * 255 + .5).astype(np.uint8), "RGBA")
    im = im.resize((width, round(width * H / W)), Image.LANCZOS)
    im.save(OUT / name, "WEBP", quality=quality, method=6)
    print(f"{name}: {im.width} x {im.height} px, {(OUT / name).stat().st_size:,} bytes")


def main(light: str, dark: str):
    OUT.mkdir(exist_ok=True)
    a = (ball(light) + ball(dark)) / 2
    save(brighten(a, .1), 640, "ball.webp", 90)
    save(edge(brighten(a, .13), 20, .2), 200, "ball-home.webp", 84)
    save(edge(lace(brighten(unlace(a), .2))), 160, "ball-site.webp", 84)


if __name__ == "__main__":
    main(*sys.argv[1:3])
