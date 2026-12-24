"""Rebuild the authors' cached corpus JSON from Supplementary Data 1."""
import csv, json
rows = list(csv.DictReader(open("repo/supplementary_data/Supplementary_Data_1_training_passages.csv", encoding="utf-8")))
rows.sort(key=lambda r: int(r["passage"]))
segs = []
for r in rows:
    w = r["text"].split()
    assert len(w) == int(r["n_words"]) == 200, (r["passage"], len(w))
    segs.append({"words": [{"text": x, "start": i * 0.5} for i, x in enumerate(w)], "duration_sec": 100.0, "seed": r["seed_prompt"]})
json.dump(segs, open("corpus.json", "w")); print(len(segs), "segments")
