from common import load_splits

splits = load_splits()

ids = {
    name: set(df["image_id"])
    for name, df in splits.items()
}

print("\n--- SPLIT INTEGRITY ---")
print("Train/Val overlap:", len(ids["train"] & ids["val"]))
print("Train/Test overlap:", len(ids["train"] & ids["test"]))
print("Val/Test overlap:", len(ids["val"] & ids["test"]))
print("Unique IDs:", len(set.union(*ids.values())))
print("Total rows:", sum(len(df) for df in splits.values()))
print("Split sizes:", {name: len(df) for name, df in splits.items()})

assert len(ids["train"] & ids["val"]) == 0
assert len(ids["train"] & ids["test"]) == 0
assert len(ids["val"] & ids["test"]) == 0
assert len(set.union(*ids.values())) == 200
assert sum(len(df) for df in splits.values()) == 200

print("\nPASS: All split-integrity checks passed.")
