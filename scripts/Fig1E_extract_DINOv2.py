
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import glob
from pathlib import Path
from typing import Optional, Literal, Dict

import joblib
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

imdir = str(ROOT / "data/things/behav1854/**/*.jpg") # path to the images used in the image-triplet study (Hebart et al., 2020)

embedding_mode_type = Literal["cls_last", "pooler", "cls_second_last"]
# "cls_last" final one (more higher-level)
# "cls_second_last" may be even more visual and less task-dependent
# another global feature

def load_dinov2_model(
    model_id: str = "facebook/dinov2-small",
    device: Optional[torch.device] = None,
):
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).eval().to(device)

    return model, processor, device


@torch.inference_mode()
def extract_embedding(
    model,
    processor,
    device: torch.device,
    image: Image.Image,
    embedding_mode: embedding_mode_type = "cls_last",
) -> torch.Tensor:
    if image.mode != "RGB":
        image = image.convert("RGB")

    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)

    if embedding_mode == "cls_second_last":
        outputs = model(pixel_values=pixel_values, output_hidden_states=True)
        # hidden_states is a tuple: (embeddings, layer1, ..., last_layer)
        # take second-to-last layer, CLS token
        embedding = outputs.hidden_states[-2][:, 0, :]
    else:
        outputs = model(pixel_values=pixel_values)
        if embedding_mode == "pooler":
            embedding = outputs.pooler_output
        else:
            embedding = outputs.last_hidden_state[:, 0, :]

    return embedding.squeeze(0).detach().cpu()


def main(
    output_path: str,
    model_id: str = "facebook/dinov2-small",
    embedding_mode: embedding_mode_type = "cls_last",
):
    model, processor, device = load_dinov2_model(model_id=model_id)

    image_paths = sorted(glob.glob(imdir, recursive=True))
    penultimate_features: Dict[str, torch.Tensor] = {}

    for image_path in tqdm(image_paths):
        try:
            image = Image.open(image_path)
            embedding = extract_embedding(
                model=model,
                processor=processor,
                device=device,
                image=image,
                embedding_mode=embedding_mode,
            )
            filename = Path(image_path).stem
            penultimate_features[filename] = embedding.numpy()
        except Exception as exc:
            # skip unreadable/corrupt images but keep going
            print(f"skipping {image_path}: {exc}")

    joblib.dump(penultimate_features, output_path)


if __name__ == "__main__":
    main(
        output_path=str(ROOT / "results/cls_last_dinov2_small_things27961.pkl"),
        model_id="facebook/dinov2-small",
        embedding_mode="cls_last",  # "cls_last", "pooler" or "cls_second_last"
    )
