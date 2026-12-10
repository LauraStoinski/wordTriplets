from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import pickle
from openai import OpenAI
import pandas as pd

# initialize client
client = OpenAI()

def extract_embeddings(df, model_name="text-embedding-3-large"):
    embedding_dict = {}

    captions = df["short_description"].tolist()

    response = client.embeddings.create(
        model=model_name,
        input=captions
    )

    # embeddings are returned in the same order as input
    for i, item in enumerate(response.data):
        unique_id = df.iloc[i]["uniqueID"]

        embedding_dict[unique_id] = {
            "image_path": df.iloc[i]["image"],
            "caption": df.iloc[i]["short_description"],
            "embedding": item.embedding
        }

    return embedding_dict



df = pd.read_csv(str(ROOT / "data/gpt_generated_image_captions.csv")) 

embedding_dict = extract_embeddings(df)

# save to pickle
with open(ROOT / "results/image_description_1854_thing_openAI_embedding.pkl", "wb") as f:
    pickle.dump(embedding_dict, f)

# check dimensionality
any_key = next(iter(embedding_dict))
print(len(embedding_dict[any_key]["embedding"]))  # should be 3072

# check alignment
assert len(embedding_dict) == len(df)
