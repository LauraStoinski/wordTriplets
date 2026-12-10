from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import os
import pickle
from typing import Any, Dict, List, Optional, Tuple
from os.path import join as pjoin

import pandas as pd
from pydantic import BaseModel, Field, ValidationError, conlist
from openai import OpenAI

client = OpenAI()


# -----------------------------
# Schemas
# -----------------------------
class anchor_item(BaseModel):
    concept: str = Field(..., description="A concrete object concept used as an anchor example.")
    reason: str = Field(..., description="One short sentence explaining why it is a good anchor.")


class anchor_set_output(BaseModel):
    feature: str
    anchors0: conlist(anchor_item, min_length=3, max_length=3)
    anchors100: conlist(anchor_item, min_length=3, max_length=3)


# -----------------------------
# Utilities
# -----------------------------
def validate_reasoning_effort(reasoning_effort: str) -> None:
    allowed_efforts = {"minimal", "low", "medium", "high"}
    if reasoning_effort not in allowed_efforts:
        raise ValueError(
            f"unsupported reasoning_effort for gpt-5: {reasoning_effort}. "
            f"allowed: {sorted(list(allowed_efforts))}"
        )


def normalize_concept_text(concept_text: str) -> str:
    return str(concept_text).strip()


def canonical_concept(concept_text: str) -> str:
    text = normalize_concept_text(concept_text).lower()
    text = " ".join(text.split())
    for prefix in ("a ", "an ", "the "):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    return text


def validate_anchor_set(
    anchors0: List[anchor_item],
    anchors100: List[anchor_item],
) -> Tuple[bool, str]:
    if len(anchors0) != 3 or len(anchors100) != 3:
        return False, "anchors must be exactly 3 for 0 and 3 for 100"

    anchors0_canon = [canonical_concept(a.concept) for a in anchors0]
    anchors100_canon = [canonical_concept(a.concept) for a in anchors100]
    all_canon = anchors0_canon + anchors100_canon

    if any(len(x) == 0 for x in all_canon):
        return False, "empty anchor concept found"

    if len(set(all_canon)) != 6:
        return False, "anchor concepts must be unique across all 6 anchors"

    return True, "ok"


# -----------------------------
# Prompt builders
# -----------------------------
def build_anchor_instructions() -> str:
    return (
        "You are selecting anchors for a semantic feature rating study.\n"
        "Return JSON that matches the required schema.\n"
        "Constraints:\n"
        "- Anchors must be concrete object concepts (not abstract words).\n"
        "- Each anchor concept MUST be a SINGLE English concrete object noun (a tangible, physical item).\n"
        "- Use the BARE head noun only: no adjectives, no determiners, no quantifiers, no multiword phrases.\n"
        "  Examples: 'cow' (ok), 'living cow' (not ok), 'a cow' (not ok).\n"
        "- Do NOT use meta-linguistic items or symbols: no letters, words, numbers, punctuation, sounds, or 'the letter X'.\n"
        "- Avoid abstractions, properties, categories, or roles (e.g., 'animal', 'container', 'tool', 'furniture').\n"
        "- Avoid the feature name itself, or anything that directly refers to the measurement.\n"
        "  (No 'letter A' for 'starts with A'; no 'alive'/'living thing' for animacy.)\n"
        "- Provide EXACTLY 3 anchors for 0 and EXACTLY 3 anchors for 100.\n"
        "- All 6 anchor concepts must be distinct (no duplicates).\n"
        "- The 0 anchors should be as close to absent as possible in ordinary reality; do not interpret 0 as ‘opposite’.\n"
        "- The 100 anchors MUST represent that the feature is essential/defining.\n"
        "- Provide one short reason for each anchor.\n"
        "- Return JSON only.\n"
    )


def build_anchor_user_input(feature_name: str) -> str:
    return (
        f'Dimension: "{feature_name}"\n'
        "Pick 3 anchors for 0 and 3 anchors for 100 on a 0-100 scale.\n"
        "Remember: anchors must be single bare concrete object nouns (e.g., 'cow'), never phrases (e.g., 'living cow')\n"
        "and never meta-linguistic items (e.g., 'letter A').\n"
        "Return JSON only."
    )


# -----------------------------
# OpenAI structured calls
# -----------------------------
def parse_structured(
    model_name: str,
    instructions: str,
    user_text: str,
    output_schema,
    reasoning_effort: str,
):
    call_kwargs = dict(
        model=model_name,
        instructions=instructions,
        input=user_text,
        text_format=output_schema,
    )

    if model_name == "gpt-5":
        validate_reasoning_effort(reasoning_effort)
        call_kwargs["reasoning"] = {"effort": reasoning_effort}

    return client.responses.parse(**call_kwargs)


# -----------------------------
# Anchor selection
# -----------------------------
def choose_anchor_set(
    feature_name: str,
    model_name: str,
    reasoning_effort: str,
    max_retries: int = 2,
) -> anchor_set_output:
    last_parsed: Optional[anchor_set_output] = None
    last_validation_msg: str = ""

    for attempt_index in range(max_retries + 1):
        try:
            response = parse_structured(
                model_name=model_name,
                instructions=build_anchor_instructions(),
                user_text=build_anchor_user_input(feature_name),
                output_schema=anchor_set_output,
                reasoning_effort=reasoning_effort,
            )

            parsed = getattr(response, "output_parsed", None)
            if parsed is None:
                raise ValueError("missing output_parsed (parse failed, refusal, or incomplete output)")

        except Exception:
            if attempt_index == max_retries:
                raise
            continue

        parsed.feature = feature_name

        for item in parsed.anchors0:
            item.concept = normalize_concept_text(item.concept)
        for item in parsed.anchors100:
            item.concept = normalize_concept_text(item.concept)

        last_parsed = parsed
        ok, msg = validate_anchor_set(parsed.anchors0, parsed.anchors100)
        last_validation_msg = msg

        if ok:
            return parsed

        # keep retrying; if we exhaust retries we will roll with the last_parsed

    # if we are here, validation failed after all attempts; roll with the last output
    if last_parsed is not None:
        return last_parsed

    # should be unreachable because we would have raised in the loop when parsing failed repeatedly
    raise RuntimeError(f"no parsed output produced; last validation msg: {last_validation_msg}")


# -----------------------------
# Persistence
# -----------------------------
def ensure_parent_dir(path: str) -> None:
    parent_dir = os.path.dirname(path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)


def load_anchors_file(anchors_path: str) -> Dict[str, Any]:
    if not os.path.exists(anchors_path):
        return {"meta": {}, "features": {}}

    try:
        with open(anchors_path, "rb") as file:
            data = pickle.load(file)
    except Exception:
        # corrupted/unreadable pickle; do not crash, just start fresh
        return {"meta": {}, "features": {}}

    if not isinstance(data, dict):
        return {"meta": {}, "features": {}}

    data.setdefault("meta", {})
    data.setdefault("features", {})
    if not isinstance(data["features"], dict):
        data["features"] = {}

    return data


def save_anchors_file(anchors_path: str, anchors_data: Dict[str, Any]) -> None:
    ensure_parent_dir(anchors_path)
    tmp_path = anchors_path + ".tmp"
    with open(tmp_path, "wb") as file:
        pickle.dump(anchors_data, file)
    os.replace(tmp_path, anchors_path)


def validate_stored_anchor_entry(entry: Any) -> Optional[anchor_set_output]:
    if not isinstance(entry, dict):
        return None
    try:
        parsed = anchor_set_output.model_validate(entry)
    except ValidationError:
        return None
    ok, _ = validate_anchor_set(parsed.anchors0, parsed.anchors100)
    if not ok:
        return None
    return parsed


# -----------------------------
# Main
# -----------------------------
def generate_anchors_for_features(
    feature_names: List[str],
    anchors_path: str,
    model_name: str = "gpt-5",
    anchor_reasoning_effort: str = "high",
) -> None:
    if model_name == "gpt-5":
        validate_reasoning_effort(anchor_reasoning_effort)

    anchors_data = load_anchors_file(anchors_path)

    anchors_data["meta"] = {
        "modelName": model_name,
        "anchorReasoningEffort": anchor_reasoning_effort,
    }

    ensure_parent_dir(anchors_path)
    save_anchors_file(anchors_path, anchors_data)

    try:
        for feature_name in feature_names:
            feature_name = str(feature_name).strip()
            if len(feature_name) == 0:
                continue

            existing = validate_stored_anchor_entry(anchors_data["features"].get(feature_name))
            if existing is not None:
                continue

            anchor_set = choose_anchor_set(
                feature_name=feature_name,
                model_name=model_name,
                reasoning_effort=anchor_reasoning_effort,
                max_retries=2,  # 3 total attempts
            )

            anchors_data["features"][feature_name] = anchor_set.model_dump()
            save_anchors_file(anchors_path, anchors_data)

    except Exception:
        # any crash: persist progress and re-raise so you still see the failure
        try:
            save_anchors_file(anchors_path, anchors_data)
        except Exception:
            pass
        raise

    finally:
        # always persist whatever we have
        try:
            save_anchors_file(anchors_path, anchors_data)
        except Exception:
            pass


if __name__ == "__main__":
    rootdir = str(ROOT)

    MODE = "final"  # "explore" or "final"

    if MODE == "explore":
        # Run features_explore for "Supplementary Figure 3"
        features_explore = ['animal-related / organic'] # List of dimension labels to test prior to the human dimension validation
        feature_names = features_explore
        anchors_path = pjoin(rootdir, "data/results/GPT5_w21_explore/GPT5_semantic_feature_anchors.pkl")
    elif MODE == "final":
        # Run final_features for estimatio of the selection-bias
        dim_labels = pd.read_csv(pjoin(rootdir, "data/results/dim_labels_hannes_gpt.007_model21_edit.csv"))
        feature_names = dim_labels["dim_label"].astype(str).tolist()
        anchors_path = pjoin(rootdir, "data/results/GPT5_w21_final/GPT5_semantic_feature_anchors.pkl")
    else:
        raise ValueError(f"unknown MODE: {MODE}")

    generate_anchors_for_features(
        feature_names=feature_names,
        anchors_path=anchors_path,
        model_name="gpt-5",
        anchor_reasoning_effort="high",
    )

