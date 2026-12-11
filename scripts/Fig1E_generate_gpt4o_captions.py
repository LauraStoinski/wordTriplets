"""
Generate one-sentence image captions with OpenAI GPT-4o.

Procedure
---------
1. Each image is loaded with Pillow and converted to RGB.
2. It is re-encoded as JPEG (Pillow defaults, quality=75) and base64-encoded.
3. It is sent to the OpenAI Chat Completions API together with a fixed text
   prompt (PROMPT below) in a single user message. Settings:
     - model:        "gpt-4o" (resolved by the API to snapshot
                     "gpt-4o-2024-08-06" for every request in our run)
     - image detail: "high"
     - all other sampling parameters (temperature, top_p, max_tokens, ...)
       were left at the API defaults; no system prompt was used.
     - one request per image, no retries, 1 s pause between requests.
4. The returned text (whitespace-stripped) is used as the caption.
   Captions were not edited afterwards.
5. The THINGS uniqueID of the object concept is extracted from the image name:
   everything before the last underscore (e.g. saffron_01b.jpg -> saffron,
   bat1_03s.jpg -> bat1).

Requirements
------------
    pip install openai pillow pandas tqdm

Usage
-----
    export OPENAI_API_KEY="sk-..."
    # default: caption all images in data/things/behav1854 (searched recursively)
    python scripts/Fig1E_generate_gpt4o_captions.py
    # or give a directory / a text file with one image path per line
    # (relative paths are resolved against the repo root)
    python scripts/Fig1E_generate_gpt4o_captions.py --images data/things/behav1854 \
        --out results/gpt4o_captions/gpt_generated_image_captions.csv

Output
------
A CSV with one row per successfully captioned image:
    uniqueID, image, short_description, image_path (relative to the repo root),
    input_tokens, output_tokens, model, whole_response
where image is the base image name (e.g. saffron_01b.jpg) and short_description
the caption.
"""

from __future__ import annotations

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import argparse
import base64
import io
import os
import time

import pandas as pd
from openai import OpenAI
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Settings used to generate the captions
# ---------------------------------------------------------------------------
MODEL = "gpt-4o"           # resolved to "gpt-4o-2024-08-06" at generation time
                           # (set to "gpt-4o-2024-08-06" to pin the exact snapshot)
DETAIL = "high"            # image input detail level
DELAY_SECONDS = 1.0        # pause between requests (rate limiting)
MAX_GENERATIONS = 1700     # upper bound on number of API calls (cost control)

PROMPT = (
    "Describe this image in one sentence, focusing only on the most important aspects. "
    "Do not use phrases like 'the image shows' but start with the description directly."
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
IMAGE_DIR = ROOT / "data/things/behav1854"  # images of the image-triplet study (Hebart et al., 2020)
OUT_CSV = ROOT / "results/gpt_generated_image_captions.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def encode_image_to_base64(img: Image.Image) -> str:
    """Re-encode a PIL image as JPEG (Pillow defaults) and return it base64-encoded."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def describe_image(client: OpenAI, img: Image.Image, prompt: str = PROMPT,
                   model: str = MODEL, detail: str = DETAIL):
    """Send one image + prompt to the Chat Completions API; return (caption, response)."""
    b64 = encode_image_to_base64(img)
    response = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": detail}},
            ],
        }],
    )
    return response.choices[0].message.content.strip(), response


def resolve(path) -> Path:
    """Resolve a path; relative paths are taken relative to the repo root."""
    p = Path(os.path.expanduser(str(path)))
    return p if p.is_absolute() else ROOT / p


def collect_image_paths(source) -> list[str]:
    """Image paths from a text file (one path per line) or a directory (recursive)."""
    p = resolve(source)
    if p.is_dir():
        return sorted(str(f) for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTENSIONS)
    with open(p) as f:
        return [str(resolve(line.strip())) for line in f if line.strip()]


def unique_id_from_image_name(image_name: str) -> str:
    """THINGS uniqueID from an image name: everything before the last underscore.

    saffron_01b.jpg -> saffron, bat1_03s.jpg -> bat1
    """
    stem = Path(image_name).stem
    if "_" not in stem:
        raise ValueError(f"Cannot extract uniqueID from image name {image_name!r}")
    return stem.rsplit("_", 1)[0]


def rel_to_root(path: str) -> str:
    """Path relative to the repo root if it lies inside it, otherwise unchanged."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return path


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", default=str(IMAGE_DIR),
                        help="Text file with one image path per line, or a directory of images "
                             "(default: data/things/behav1854).")
    parser.add_argument("--out", default=str(OUT_CSV),
                        help="Output CSV path (default: results/gpt_generated_image_captions.csv).")
    parser.add_argument("--max-generations", type=int, default=MAX_GENERATIONS)
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Please set the OPENAI_API_KEY environment variable.")
    client = OpenAI(api_key=api_key)

    image_paths = collect_image_paths(args.images)
    rows, n_errors = [], 0

    with tqdm(total=min(len(image_paths), args.max_generations),
              desc="Generating captions") as pbar:
        for img_path in image_paths:
            if len(rows) >= args.max_generations:
                break
            if not os.path.exists(img_path):
                n_errors += 1
                continue
            try:
                img = Image.open(img_path).convert("RGB")
                caption, resp = describe_image(client, img)
                image_name = os.path.basename(img_path)
                rows.append({
                    "uniqueID": unique_id_from_image_name(image_name),
                    "image": image_name,              # base image name
                    "short_description": caption,     # GPT-4o caption
                    "image_path": rel_to_root(img_path),
                    "input_tokens": resp.usage.prompt_tokens,
                    "output_tokens": resp.usage.completion_tokens,
                    "model": resp.model,
                    "whole_response": str(resp),
                })
            except Exception as e:  # skip images that fail, keep going
                print(f"Error for {img_path}: {e}")
                n_errors += 1
            time.sleep(DELAY_SECONDS)
            pbar.set_postfix(captions=len(rows),
                             in_tokens=sum(r["input_tokens"] for r in rows),
                             out_tokens=sum(r["output_tokens"] for r in rows))
            pbar.update(1)

    if n_errors:
        print(f"{n_errors} images could not be loaded or captioned.")

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {len(rows)} captions to {out}")


if __name__ == "__main__":
    main()
