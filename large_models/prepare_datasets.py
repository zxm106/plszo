from datasets import load_dataset
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# SuperGLUE 数据集配置
superglue_tasks = ["rte", "cb", "boolq", "wsc.fixed", "wic", "copa", "multirc", "record"]

print("=" * 50)
print("Downloading SuperGLUE datasets...")
print("=" * 50)

for task in superglue_tasks:
    try:
        print(f"\n[{task}] Downloading...")
        d = load_dataset("super_glue", task)
        print(f"[{task}] ✓ Success! Train: {len(d['train'])}, Val: {len(d['validation'])}")
    except Exception as e:
        print(f"[{task}] ✗ Failed: {e}")

# GLUE 数据集
print("\n" + "=" * 50)
print("Downloading GLUE datasets...")
print("=" * 50)

glue_tasks = ["sst2"]
for task in glue_tasks:
    try:
        print(f"\n[{task}] Downloading...")
        d = load_dataset("glue", task)
        print(f"[{task}] ✓ Success! Train: {len(d['train'])}, Val: {len(d['validation'])}")
    except Exception as e:
        print(f"[{task}] ✗ Failed: {e}")

# SQuAD / DROP
print("\n" + "=" * 50)
print("Downloading other datasets...")
print("=" * 50)

other_tasks = [
    ("squad", None),
    ("drop", None),
]

for dataset_name, config in other_tasks:
    try:
        print(f"\n[{dataset_name}] Downloading...")
        if config:
            d = load_dataset(dataset_name, config)
        else:
            d = load_dataset(dataset_name)
        print(f"[{dataset_name}] ✓ Success!")
    except Exception as e:
        print(f"[{dataset_name}] ✗ Failed: {e}")

print("\n" + "=" * 50)
print("All datasets prepared!")
print("=" * 50)