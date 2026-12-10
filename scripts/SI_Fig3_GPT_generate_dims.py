
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import json
import os
import random
import pickle
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
from os.path import join as pjoin

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError, conint, conlist
from openai import OpenAI

client = OpenAI()


# -----------------------------
# Pydantic compatibility helpers
# -----------------------------
def makeFixedLenList(itemType, length: int):
    # Pydantic v2 uses min_length/max_length, v1 uses min_items/max_items
    try:
        return conlist(itemType, min_length=length, max_length=length)
    except TypeError:
        return conlist(itemType, min_items=length, max_items=length)


ratingInt = conint(ge=0, le=100)


# -----------------------------
# Schemas
# -----------------------------
class AnchorItem(BaseModel):
    concept: str = Field(..., description="A concrete object concept used as an anchor example.")
    reason: str = Field(..., description="One short sentence explaining why it is a good anchor.")


AnchorsFixed3 = makeFixedLenList(AnchorItem, 3)


class AnchorSetOutput(BaseModel):
    feature: str
    anchors0: AnchorsFixed3
    anchors100: AnchorsFixed3


class RatingRow(BaseModel):
    concept: str
    # Optional so failures can be None
    rating: Optional[float]


class RatingOutput(BaseModel):
    feature: str
    ratings: List[RatingRow]


# -----------------------------
# Utilities
# -----------------------------
def validateReasoningEffort(reasoningEffort: str) -> None:
    allowedEfforts = {"minimal", "low", "medium", "high"}
    if reasoningEffort not in allowedEfforts:
        raise ValueError(
            f"unsupported reasoningEffort for gpt-5: {reasoningEffort}. "
            f"allowed: {sorted(list(allowedEfforts))}"
        )


def normalizeConceptText(conceptText: str) -> str:
    return str(conceptText).strip()


def shuffleConcepts(concepts: List[str]) -> List[str]:
    shuffled = concepts.copy()
    random.shuffle(shuffled)
    return shuffled


def chunkList(items: List[str], chunkSize: int) -> List[List[str]]:
    if chunkSize <= 0:
        raise ValueError(f"chunkSize must be > 0, got {chunkSize}")
    return [items[i : i + chunkSize] for i in range(0, len(items), chunkSize)]


def validateRatings(expectedConcepts: List[str], ratings: List[RatingRow]) -> Tuple[bool, str]:
    expectedNorm = [normalizeConceptText(c) for c in expectedConcepts]
    expectedSet = set(expectedNorm)

    gotList = [normalizeConceptText(r.concept) for r in ratings]
    gotSet = set(gotList)

    if len(gotList) != len(gotSet):
        return False, "duplicate concepts in model output"
    if gotSet != expectedSet:
        missing = sorted(list(expectedSet - gotSet))[:10]
        extra = sorted(list(gotSet - expectedSet))[:10]
        return False, f"mismatch concepts. missing (first 10): {missing}. extra (first 10): {extra}"
    return True, "ok"


def coerceRatingToValidOrNone(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        valueFloat = float(value)
    except Exception:
        return None
    if np.isnan(valueFloat):
        return None
    if valueFloat < 0 or valueFloat > 100:
        return None
    return valueFloat


def repairRatings(expectedConcepts: List[str], rawRatings: List[RatingRow]) -> List[RatingRow]:
    # Keep first occurrence; ignore extras; fill missing with None.
    ratingMap: Dict[str, Optional[float]] = {}
    for item in rawRatings:
        conceptNorm = normalizeConceptText(item.concept)
        if conceptNorm in ratingMap:
            continue
        ratingMap[conceptNorm] = coerceRatingToValidOrNone(item.rating)

    repaired: List[RatingRow] = []
    for concept in expectedConcepts:
        conceptNorm = normalizeConceptText(concept)
        repaired.append(RatingRow(concept=conceptNorm, rating=ratingMap.get(conceptNorm, None)))
    return repaired


def makeNaNRatings(expectedConcepts: List[str]) -> List[RatingRow]:
    return [RatingRow(concept=normalizeConceptText(c), rating=None) for c in expectedConcepts]


def loadAnchorsFile(anchorsPath: str) -> Dict[str, Any]:
    if not os.path.exists(anchorsPath):
        raise FileNotFoundError(f"anchors file not found: {anchorsPath}")
    with open(anchorsPath, "rb") as file:
        data = pickle.load(file)
    if not isinstance(data, dict) or "features" not in data:
        raise ValueError("anchors file has unexpected format (expected dict with key 'features')")
    if not isinstance(data["features"], dict):
        raise ValueError("anchors file has unexpected format: 'features' must be a dict")
    return data


def getAnchorSetFromFile(anchorsData: Dict[str, Any], featureName: str) -> AnchorSetOutput:
    entry = anchorsData["features"].get(featureName)
    if entry is None:
        raise KeyError(f"no anchors found for feature: {featureName}")

    # Many anchor files store just {"anchors0": [...], "anchors100": [...]} under the feature key.
    # Inject feature if missing so schema validation doesn't fail for that reason alone.
    if isinstance(entry, dict) and "feature" not in entry:
        entry = dict(entry)
        entry["feature"] = featureName

    try:
        # Pydantic v2:
        if hasattr(AnchorSetOutput, "model_validate"):
            parsed = AnchorSetOutput.model_validate(entry)
        else:
            # Pydantic v1:
            parsed = AnchorSetOutput.parse_obj(entry)
    except ValidationError as exc:
        raise ValueError(f"invalid anchors entry for feature {featureName}: {exc}") from exc

    for item in parsed.anchors0:
        item.concept = normalizeConceptText(item.concept)
    for item in parsed.anchors100:
        item.concept = normalizeConceptText(item.concept)

    return parsed


def sleepWithBackoff(attemptIndex: int, baseSeconds: float = 1.0, maxSeconds: float = 20.0) -> None:
    delay = min(maxSeconds, baseSeconds * (2**attemptIndex))
    delay = delay + random.random()
    time.sleep(delay)


def getRetryAfterSeconds(exc: Exception) -> Optional[float]:
    try:
        responseObj = getattr(exc, "response", None)
        if responseObj is None:
            return None
        headers = getattr(responseObj, "headers", None)
        if headers is None:
            return None
        retryAfter = headers.get("retry-after") or headers.get("Retry-After")
        if retryAfter is None:
            return None
        return float(retryAfter)
    except Exception:
        return None


def ensureDir(pathStr: str) -> None:
    if pathStr == "":
        return
    os.makedirs(pathStr, exist_ok=True)


def atomicPickleDump(obj: Any, outPath: str) -> None:
    outDir = os.path.dirname(outPath)
    ensureDir(outDir)

    tmpFd, tmpPath = tempfile.mkstemp(dir=outDir, suffix=".tmp")
    os.close(tmpFd)
    try:
        with open(tmpPath, "wb") as file:
            pickle.dump(obj, file)
        os.replace(tmpPath, outPath)  # atomic on POSIX
    finally:
        if os.path.exists(tmpPath):
            try:
                os.remove(tmpPath)
            except Exception:
                pass


def makeRunFilePath(outputDir: str, featureName: str, runIndex: int) -> str:
    safeFeature = "".join([c if c.isalnum() or c in ("-", "_") else "_" for c in featureName.strip()])
    fileName = f"feature_{safeFeature}__run_{runIndex:03d}.pkl"
    return pjoin(outputDir, fileName)


def getRunNaNFraction(ratingsMap: Dict[str, Optional[float]]) -> float:
    values = list(ratingsMap.values())
    if len(values) == 0:
        return 1.0
    return sum(v is None for v in values) / len(values)


def isRunComplete(outPath: str, expectedConcepts: List[str], maxNaNFrac: float) -> bool:
    # A run counts as done only if the file exists, covers all concepts and is (almost) NaN-free.
    # Files written while the API was failing contain only NaNs and must be redone.
    if not os.path.exists(outPath):
        return False
    try:
        with open(outPath, "rb") as file:
            data = pickle.load(file)
        ratingsMap = data["ratingsMap"]
    except Exception:
        return False
    if "runError" in data or "anchorError" in data:
        return False
    if set(ratingsMap.keys()) != set(expectedConcepts):
        return False
    return getRunNaNFraction(ratingsMap) <= maxNaNFrac


# -----------------------------
# Prompt builders
# -----------------------------
def buildRatingInstructions() -> str:
    return (
        "System / Context: You are simulating a semantic feature norming study.\n\n"
        "Important constraints:\n"
        "- Consider ONLY the provided dimension. Treat this dimension as the only one that exists.\n"
        "- Provide JSON that matches the required schema.\n\n"
        "The Task: Rate the provided list of object concepts on a single feature dimension.\n\n"
        "The Scale (0-100):\n"
        "0 (Absent): As close to absent as possible in ordinary reality; do not interpret 0 as 'opposite'.\n"
        "100 (Essential/Defining): This feature is a defining, intrinsic characteristic of the object.\n"
        "Use the full range with nuanced numbers (e.g., 13, 87, 42).\n\n"
        "Anchors:\n"
        "- Use all the provided 0-anchors and 100-anchors to calibrate the scale.\n"
        "- Treat the anchor sets as a joint reference; do not pick a single anchor and ignore the others.\n"
        "- Do not invent extra fields.\n"
    )


def buildRatingUserInput(
    featureName: str,
    concepts: List[str],
    anchors0Concepts: List[str],
    anchors100Concepts: List[str],
) -> str:
    payload = {
        "dimension": featureName,
        "anchors_for_0": anchors0Concepts,
        "anchors_for_100": anchors100Concepts,
        "concepts_to_rate": concepts,
    }
    # Safe JSON encoding (handles quotes, backslashes, unicode)
    return json.dumps(payload, ensure_ascii=False) + "\nReturn JSON only."


# -----------------------------
# OpenAI structured calls
# -----------------------------
def parseStructured(
    modelName: str,
    instructions: str,
    userText: str,
    outputSchema,
    reasoningEffort: str,
):
    if not hasattr(client, "responses") or not hasattr(client.responses, "parse"):
        raise RuntimeError(
            "OpenAI SDK does not support client.responses.parse in this environment. "
            "Pin a newer openai package, or implement a fallback parser."
        )

    callKwargs = dict(
        model=modelName,
        instructions=instructions,
        input=userText,
        text_format=outputSchema,
    )

    if modelName == "gpt-5":
        validateReasoningEffort(reasoningEffort)
        callKwargs["reasoning"] = {"effort": reasoningEffort}

    return client.responses.parse(**callKwargs)


# -----------------------------
# Rating chunks
# -----------------------------
def rateConceptChunk(
    featureName: str,
    conceptsChunk: List[str],
    anchors0Concepts: List[str],
    anchors100Concepts: List[str],
    modelName: str,
    reasoningEffort: str,
    maxRetries: int = 3,
    verbose: bool = True,
) -> List[RatingRow]:
    expectedChunk = [normalizeConceptText(c) for c in conceptsChunk]
    anchors0Concepts = [normalizeConceptText(a) for a in anchors0Concepts]
    anchors100Concepts = [normalizeConceptText(a) for a in anchors100Concepts]

    lastError: Optional[Exception] = None

    for attemptIndex in range(maxRetries + 1):
        try:
            response = parseStructured(
                modelName=modelName,
                instructions=buildRatingInstructions(),
                userText=buildRatingUserInput(
                    featureName=featureName,
                    concepts=expectedChunk,
                    anchors0Concepts=anchors0Concepts,
                    anchors100Concepts=anchors100Concepts,
                ),
                outputSchema=RatingOutput,
                reasoningEffort=reasoningEffort,
            )
            parsed = response.output_parsed
            if parsed is None:
                raise ValueError("no output_parsed returned by responses.parse")

            parsed.feature = featureName
            for ratingItem in parsed.ratings:
                ratingItem.concept = normalizeConceptText(ratingItem.concept)
                ratingItem.rating = coerceRatingToValidOrNone(ratingItem.rating)

            ok, _msg = validateRatings(expectedChunk, parsed.ratings)
            if ok:
                return parsed.ratings

            return repairRatings(expectedChunk, parsed.ratings)

        except Exception as exc:
            lastError = exc

            if attemptIndex == maxRetries:
                if verbose:
                    print(
                        f"[WARN] feature={featureName} chunkSize={len(expectedChunk)} "
                        f"failed after retries; inserting NaNs. lastError={type(exc).__name__}: {exc}"
                    )
                return makeNaNRatings(expectedChunk)

            retryAfterSeconds = getRetryAfterSeconds(exc)
            if retryAfterSeconds is not None and retryAfterSeconds > 0:
                if verbose:
                    print(
                        f"[WARN] feature={featureName} retry-after={retryAfterSeconds:.2f}s "
                        f"error={type(exc).__name__}: {exc}"
                    )
                time.sleep(retryAfterSeconds + random.random())
            else:
                if verbose:
                    print(
                        f"[WARN] feature={featureName} attempt={attemptIndex+1}/{maxRetries+1} "
                        f"error={type(exc).__name__}: {exc} (backoff)"
                    )
                sleepWithBackoff(attemptIndex)

    if verbose and lastError is not None:
        print(f"[WARN] unreachable path hit; inserting NaNs. lastError={type(lastError).__name__}: {lastError}")
    return makeNaNRatings(expectedChunk)


# -----------------------------
# Run-wise saving (no z, no averaging)
# -----------------------------
def rateFeatureRunAndSave(
    featureName: str,
    runIndex: int,
    concepts: List[str],
    anchorSet: AnchorSetOutput,
    modelName: str,
    ratingReasoningEffort: str,
    maxConceptsPerCall: int,
    outputDir: str,
    meta: Dict[str, Any],
    verbose: bool = True,
    abortNaNFrac: float = 0.5,
) -> None:
    conceptsNorm = [normalizeConceptText(c) for c in concepts]
    anchors0Concepts = [normalizeConceptText(a.concept) for a in anchorSet.anchors0]
    anchors100Concepts = [normalizeConceptText(a.concept) for a in anchorSet.anchors100]

    if len(set(conceptsNorm)) != len(conceptsNorm) and verbose:
        print(f"[WARN] feature={featureName} input concepts contain duplicates. Consider de-duplicating upstream.")

    runError: Optional[str] = None
    ratingsAll: List[RatingRow] = []

    try:
        shuffledConcepts = shuffleConcepts(conceptsNorm)
        conceptChunks = chunkList(shuffledConcepts, maxConceptsPerCall)

        for conceptsChunk in conceptChunks:
            ratingsChunk = rateConceptChunk(
                featureName=featureName,
                conceptsChunk=conceptsChunk,
                anchors0Concepts=anchors0Concepts,
                anchors100Concepts=anchors100Concepts,
                modelName=modelName,
                reasoningEffort=ratingReasoningEffort,
                verbose=verbose,
            )
            ratingsAll.extend(ratingsChunk)

        # Repair to guarantee one row per concept in this run (ordered by shuffledConcepts)
        ratingsAll = repairRatings(shuffledConcepts, ratingsAll)

    except Exception as exc:
        runError = f"{type(exc).__name__}: {exc}"
        if verbose:
            print(
                f"[WARN] feature={featureName} runIndex={runIndex} crashed; inserting full-run NaNs. "
                f"error={runError}"
            )
        ratingsAll = makeNaNRatings(conceptsNorm)

    # Build a compact, run-wise payload
    runPayload: Dict[str, Any] = {
        "meta": meta,
        "feature": featureName,
        "runIndex": runIndex,
        "anchors0": [a.model_dump() if hasattr(a, "model_dump") else a.dict() for a in anchorSet.anchors0],
        "anchors100": [a.model_dump() if hasattr(a, "model_dump") else a.dict() for a in anchorSet.anchors100],
        "ratingsList": [{"concept": r.concept, "rating": (None if r.rating is None else float(r.rating))} for r in ratingsAll],
        "ratingsMap": {r.concept: (None if r.rating is None else float(r.rating)) for r in ratingsAll},
    }
    if runError is not None:
        runPayload["runError"] = runError

    # Fail fast: if (almost) everything is NaN, the API is likely failing systematically
    # (quota, auth, network). Don't write a useless file and don't burn through the remaining dims.
    nanFrac = getRunNaNFraction(runPayload["ratingsMap"])
    if nanFrac > abortNaNFrac:
        raise RuntimeError(
            f"feature={featureName} runIndex={runIndex}: {nanFrac:.1%} NaN ratings "
            f"(> {abortNaNFrac:.0%}); not saving and aborting. Check API key/quota, then rerun to resume."
        )

    outPath = makeRunFilePath(outputDir=outputDir, featureName=featureName, runIndex=runIndex)
    atomicPickleDump(runPayload, outPath)

    if verbose:
        print(f"[OK] saved run file: {outPath}")


def rateConceptsOnFeaturesUsingAnchors_runwise_only(
    concepts: List[str],
    featureNames: List[str],
    anchorsPath: str,
    outputDir: str,
    nRunsPerFeature: int = 2,
    modelName: str = "gpt-5",
    ratingReasoningEffort: str = "low",
    maxConceptsPerCall: int = 250,
    seed: int = 27,
    verbose: bool = True,
    resume: bool = True,
    maxNaNFracComplete: float = 0.01,
    abortNaNFrac: float = 0.5,
) -> None:
    random.seed(seed)
    np.random.seed(seed)

    if modelName == "gpt-5":
        validateReasoningEffort(ratingReasoningEffort)

    ensureDir(outputDir)

    anchorsData = loadAnchorsFile(anchorsPath)

    conceptsNorm = [normalizeConceptText(c) for c in concepts]
    featureNamesNorm = [str(f).strip() for f in featureNames]

    meta: Dict[str, Any] = {
        "modelName": modelName,
        "nRunsPerFeature": nRunsPerFeature,
        "ratingReasoningEffort": ratingReasoningEffort,
        "maxConceptsPerCall": maxConceptsPerCall,
        "seed": seed,
        "anchorsPath": anchorsPath,
        "anchorsMeta": anchorsData.get("meta", {}),
    }

    # Resume: figure out which (feature, run) pairs still need to be done
    todo: Dict[str, List[int]] = {}
    for featureName in featureNamesNorm:
        runsTodo = [
            runIndex
            for runIndex in range(nRunsPerFeature)
            if not (
                resume
                and isRunComplete(
                    makeRunFilePath(outputDir, featureName, runIndex), conceptsNorm, maxNaNFracComplete
                )
            )
        ]
        if runsTodo:
            todo[featureName] = runsTodo
    if verbose:
        nTotal = len(featureNamesNorm) * nRunsPerFeature
        nTodo = sum(len(v) for v in todo.values())
        print(f"[INFO] {nTotal - nTodo}/{nTotal} runs already complete; {nTodo} runs to do "
              f"across {len(todo)} features.")

    for featureName in featureNamesNorm:
        if featureName not in todo:
            if verbose:
                print(f"[SKIP] feature={featureName} all runs complete")
            continue
        # Resolve anchors per feature (but don't kill the whole job if anchors are bad)
        try:
            anchorSet = getAnchorSetFromFile(anchorsData, featureName)
        except Exception as exc:
            anchorError = f"{type(exc).__name__}: {exc}"
            if verbose:
                print(f"[WARN] feature={featureName} anchors invalid; will save NaN runs. error={anchorError}")

            # Create a dummy anchor set to keep payload structure consistent
            dummyEntry = {"feature": featureName, "anchors0": [], "anchors100": []}
            if hasattr(AnchorSetOutput, "model_validate"):
                # This will fail because fixed length lists are required. So instead: store anchors separately.
                # We'll just skip schema and create a minimal placeholder object-like dict in payload later.
                pass

            # For invalid anchors, still save run-wise files with NaNs and an anchorError
            for runIndex in todo[featureName]:
                runPayload: Dict[str, Any] = {
                    "meta": meta,
                    "feature": featureName,
                    "runIndex": runIndex,
                    "anchors0": [],
                    "anchors100": [],
                    "anchorError": anchorError,
                    "ratingsList": [{"concept": c, "rating": None} for c in conceptsNorm],
                    "ratingsMap": {c: None for c in conceptsNorm},
                }
                outPath = makeRunFilePath(outputDir=outputDir, featureName=featureName, runIndex=runIndex)
                atomicPickleDump(runPayload, outPath)
                if verbose:
                    print(f"[OK] saved run file (anchors invalid): {outPath}")
            continue

        # Valid anchors: do each run and save immediately
        for runIndex in todo[featureName]:
            if verbose:
                print(f"[RUN] feature={featureName} runIndex={runIndex}")
            rateFeatureRunAndSave(
                featureName=featureName,
                runIndex=runIndex,
                concepts=conceptsNorm,
                anchorSet=anchorSet,
                modelName=modelName,
                ratingReasoningEffort=ratingReasoningEffort,
                maxConceptsPerCall=maxConceptsPerCall,
                outputDir=outputDir,
                meta=meta,
                verbose=verbose,
                abortNaNFrac=abortNaNFrac,
            )


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    rootdir = str(ROOT)

    labelsAll = pd.read_csv(pjoin(rootdir, "data/triplets/triplet_labels_str2int.csv"))
    concepts = labelsAll["word"].astype(str).tolist()

    MODE = "final"  # "explore" or "final"

    if MODE == "explore":
        #mapping = pd.read_csv(str(ROOT / "data/results/GPT5_w21_explore/GPT_w21_ratings_mapping_newdims_v4.csv"))
        #features_new = mapping["new_label"].tolist()

        features_new = [
           "mechanical artifacts / tool-related", "mechanical artifacts / tool-related / made of metal",
           "lighting-related / upright / vertical columnar", "upright / vertical columnar",
           "city-related / urban fixtures related", "public-space related / urban fixtures related",
           "household utilities / maintenance-related",
           "boxy / voluminous",
           "medicine-related / clinical-care related",
           "string-related / fastening-related",
           "valuable / luxury-related",
           "body-related / person-related"
        ]
        featureNames = features_new
        anchorsPath = pjoin(rootdir, "data/results/GPT5_w21_explore/GPT5_semantic_feature_anchors_newdims_v4.pkl")
        outputDir = pjoin(rootdir, "data/results/GPT5_w21_explore/runs_newdims_v3")
    elif MODE == "final":
        # Final dimension labels (same source as SI_Fig3_generate_anchors.py final mode)
        dimLabels = pd.read_csv(pjoin(rootdir, "data/results/dim_labels_hannes_gpt.007_model21_edit.csv"))
        featureNames = dimLabels["dim_label"].astype(str).tolist()
        anchorsPath = pjoin(rootdir, "data/results/GPT5_w21_final/GPT5_semantic_feature_anchors.pkl")
        outputDir = pjoin(rootdir, "data/results/GPT5_w21_final/runs")
    else:
        raise ValueError(f"unknown MODE: {MODE}")

    rateConceptsOnFeaturesUsingAnchors_runwise_only(
        concepts=concepts,
        featureNames=featureNames,
        anchorsPath=anchorsPath,
        outputDir=outputDir,
        nRunsPerFeature=1,
        modelName="gpt-5",
        ratingReasoningEffort="low",
        maxConceptsPerCall=250,
        seed=27,
        verbose=True,
    )
