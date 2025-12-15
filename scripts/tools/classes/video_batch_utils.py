import re
from pathlib import Path

BATCH_RE = re.compile(r"(?P<batch>\d{2}_\d{2})")

def list_video_batches(videos_dir: Path) -> dict[str, list[Path]]:
    batches: dict[str, list[Path]] = {}
    for p in sorted(videos_dir.glob("*.mp4")):
        m = BATCH_RE.search(p.stem)
        if not m:
            continue
        b = m.group("batch")
        batches.setdefault(b, []).append(p)
    return batches

def prompt_pick_batch(batches: dict[str, list[Path]]) -> tuple[str, list[Path]]:
    keys = sorted(batches.keys())
    if not keys:
        raise FileNotFoundError(
            "No batch-pattern videos found in /videos (expected names like 14_55_*.mp4)"
        )

    print("\nAvailable batches:")
    for i, k in enumerate(keys, 1):
        print(f"  [{i}] {k} ({len(batches[k])} videos)")
        for p in batches[k]:
            print(f"      - {p.name}")

    while True:
        choice = input("\nPick a batch number: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(keys):
            k = keys[int(choice) - 1]
            return k, batches[k]
        print("Invalid choice.")
