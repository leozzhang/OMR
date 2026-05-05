"""Ingest MUSCIMA++ v1 candidate staves into the labels.jsonl + images format.

Usage:
    # Debug: stop after processing the first N candidates and save visualisations
    python scripts/ingest_muscima.py --out_dir data/muscima_v1 --debug_first_n 12

    # Full ingest
    python scripts/ingest_muscima.py --out_dir data/muscima_v1 --full
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

from ohmr.data.muscima import (
    classify_staff,
    crop_staff_strip,
    find_staves,
    iter_pages,
    nodes_in_staff,
)
from ohmr.data.muscima_to_tokens import staff_to_tokens
from ohmr.data.vocab import Vocabulary

ANN_DIR = Path("data/muscima_pp_full/v2.0/data/annotations")
IMG_DIR = Path("data/muscima_pp_full/v2.0/data/images")


# ---------------------------------------------------------------------------
# Diagnostic classifiers
# ---------------------------------------------------------------------------


def _keysig_stat(staff_node, all_nodes: list) -> str:
    """Return a keysig category label for diagnostic counting."""
    node_by_id = {n.id: n for n in all_nodes}
    content = nodes_in_staff(staff_node, all_nodes)
    ks_nodes = [n for n in content if n.class_name == "keySignature"]
    if not ks_nodes:
        return "none"
    children = [node_by_id[lid] for lid in ks_nodes[0].outlinks if lid in node_by_id]
    n_sharps = sum(1 for n in children if n.class_name == "accidentalSharp")
    n_flats = sum(1 for n in children if n.class_name == "accidentalFlat")
    if n_sharps > 0 and n_flats > 0:
        return "mixed/error"
    if n_sharps == 0 and n_flats == 0:
        return "keysig-0"
    if n_sharps == 1:
        return "keysig-1s"
    if n_flats == 1:
        return "keysig-1f"
    if n_sharps == 2:
        return "2_sharps"
    if n_flats == 2:
        return "2_flats"
    if n_sharps == 3:
        return "3_sharps"
    if n_flats == 3:
        return "3_flats"
    if n_sharps >= 4:
        return "4+_sharps"
    return "4+_flats"


def _timesig_stat(staff_node, all_nodes: list) -> str:
    """Return a time-signature category label for diagnostic counting."""
    content = nodes_in_staff(staff_node, all_nodes)
    for n in content:
        if n.class_name == "timeSigCommon":
            return "timesig-4/4"
        if n.class_name == "timeSigCutCommon":
            return "cut_time"
        if n.class_name == "timeSignature":
            return "other"
    return "none"


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


def _load_page_image(page_id: str) -> np.ndarray | None:
    path = IMG_DIR / f"{page_id}.png"
    if not path.exists():
        return None
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def _save_debug_grid(entries: list[tuple[str, np.ndarray, list[str]]], out_path: Path) -> None:
    n = len(entries)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 1, figsize=(24, n * 2.2))
    if n == 1:
        axes = [axes]
    for ax, (label, strip, tokens) in zip(axes, entries):
        h, w = strip.shape[:2]
        if h > 0 and w > 0:
            scale = 80 / h
            new_w = max(1, int(w * scale))
            resized = cv2.resize(strip, (new_w, 80), interpolation=cv2.INTER_AREA)
        else:
            resized = strip
        ax.imshow(resized, cmap="gray_r", aspect="auto")
        tok_str = " ".join(t for t in tokens if t not in ("<sos>", "<eos>"))
        ax.set_title(f"{label}\n{tok_str}", fontsize=7, loc="left", pad=2)
        ax.axis("off")
    plt.tight_layout(pad=0.5)
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved debug grid -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------

_KEYSIG_ROWS = [
    ("keysig-0",   "keysig-0   (C major)"),
    ("keysig-1s",  "keysig-1s  (G major)"),
    ("keysig-1f",  "keysig-1f  (F major)"),
    ("2_sharps",   "2_sharps   (D major)"),
    ("2_flats",    "2_flats    (Bb major)"),
    ("3_sharps",   "3_sharps   (A major)"),
    ("3_flats",    "3_flats    (Eb major)"),
    ("4+_sharps",  "4+_sharps"),
    ("4+_flats",   "4+_flats"),
    ("mixed/error","mixed/error"),
    ("none",       "none"),
]

_TIMESIG_ROWS = [
    ("timesig-4/4", "timesig-4/4"),
    ("timesig-3/4", "timesig-3/4"),
    ("2/4",         "2/4"),
    ("6/8",         "6/8"),
    ("cut_time",    "cut_time (2/2)"),
    ("other",       "other"),
    ("none",        "none"),
]


def _print_report(
    n_candidates: int,
    n_kept: int,
    writers_kept: set[str],
    skip_reasons: Counter,
    keysig_counter: Counter,
    timesig_counter: Counter,
    full: bool,
) -> None:
    sep = "=" * 52
    print(f"\n{sep}", flush=True)
    print("MUSCIMA++ Ingest Complete" if full else "MUSCIMA++ Debug Report", flush=True)
    print(sep, flush=True)
    print(f"  Total v1 candidates examined: {n_candidates}", flush=True)
    print(f"  Kept (converted):             {n_kept}", flush=True)
    print(f"  Unique writers in kept:       {len(writers_kept)}", flush=True)

    print(f"\nKeysig distribution among ALL candidates examined (not just kept):", flush=True)
    for key, label in _KEYSIG_ROWS:
        cnt = keysig_counter.get(key, 0)
        if cnt or key in ("keysig-0", "keysig-1s", "keysig-1f"):
            print(f"  {label:<28}: {cnt}", flush=True)

    print(f"\nTime signature distribution among ALL candidates:", flush=True)
    for key, label in _TIMESIG_ROWS:
        cnt = timesig_counter.get(key, 0)
        if cnt or key in ("timesig-4/4", "timesig-3/4", "2/4", "6/8"):
            print(f"  {label:<28}: {cnt}", flush=True)

    if skip_reasons:
        print(f"\nFinal skip reasons:", flush=True)
        for reason, count in sorted(skip_reasons.items(), key=lambda x: -x[1]):
            print(f"  {reason:<30}: {count}", flush=True)
        top_reason, top_count = skip_reasons.most_common(1)[0]
        print(f"\n  Largest skip category: {top_reason} ({top_count})", flush=True)

    print(f"\n  Output: {Path('data/muscima_v1')}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, default=Path("data/muscima_v1"))
    parser.add_argument(
        "--debug_first_n",
        type=int,
        default=0,
        help="Stop after this many kept staves and save debug visuals (0 = disabled).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run the full ingest (overrides --debug_first_n).",
    )
    args = parser.parse_args()

    if not args.full and args.debug_first_n == 0:
        print("Specify --debug_first_n N or --full.", flush=True)
        sys.exit(1)

    vocab = Vocabulary()
    out_dir: Path = args.out_dir
    img_out_dir = out_dir / "images"
    img_out_dir.mkdir(parents=True, exist_ok=True)

    labels_path = out_dir / "labels.jsonl"
    label_file = open(labels_path, "w", encoding="utf-8")

    debug_entries: list[tuple[str, np.ndarray, list[str]]] = []
    skip_reasons: Counter = Counter()
    keysig_counter: Counter = Counter()
    timesig_counter: Counter = Counter()
    n_candidates = 0
    n_kept = 0
    writers_kept: set[str] = set()

    stop_after: int | None = args.debug_first_n if not args.full else None

    print("Ingesting MUSCIMA++ candidates...", flush=True)

    stop = False
    for page_id, nodes in iter_pages(ANN_DIR):
        if stop:
            break
        staves = find_staves(nodes)
        page_img = None  # loaded lazily

        for staff_idx, staff in enumerate(staves):
            content = nodes_in_staff(staff, nodes)
            clf = classify_staff(staff, content)
            if not clf["is_v1_candidate"]:
                continue

            n_candidates += 1

            # Diagnostic stats — must run before any early return
            ks_cat = _keysig_stat(staff, nodes)
            ts_cat = _timesig_stat(staff, nodes)
            keysig_counter[ks_cat] += 1
            timesig_counter[ts_cat] += 1

            # Debug gate: stop accepting new staves once target is reached
            if stop_after is not None and n_kept >= stop_after:
                stop = True
                break

            tokens, skip_reason = staff_to_tokens(staff, nodes)
            if skip_reason is not None:
                skip_reasons[skip_reason] += 1
                continue

            # Load page image lazily
            if page_img is None:
                page_img = _load_page_image(page_id)
            if page_img is None:
                skip_reasons["image_not_found"] += 1
                continue

            # Crop and invert: MUSCIMA++ is white-on-black; we store black-on-white
            strip = crop_staff_strip(page_img, staff)
            strip_rgb = cv2.bitwise_not(strip)

            img_filename = f"images/{n_kept:06d}.png"
            cv2.imwrite(str(out_dir / img_filename), strip_rgb)

            token_ids = vocab.encode(tokens)
            writer = page_id.split("_")[1] if "_" in page_id else page_id
            writers_kept.add(writer)

            record = {
                "idx": n_kept,
                "image": img_filename,
                "kern": None,
                "tokens": tokens,
                "token_ids": token_ids,
                "page_id": page_id,
                "staff_idx": staff_idx,
            }
            label_file.write(json.dumps(record) + "\n")

            if stop_after is not None:
                debug_entries.append((
                    f"{page_id} | staff {staff_idx}",
                    strip_rgb,
                    tokens,
                ))

            n_kept += 1

    label_file.close()

    if stop_after is not None:
        debug_out = out_dir / "debug_grid.png"
        _save_debug_grid(debug_entries, debug_out)
        print(f"  Debug grid: {debug_out}", flush=True)

    _print_report(
        n_candidates=n_candidates,
        n_kept=n_kept,
        writers_kept=writers_kept,
        skip_reasons=skip_reasons,
        keysig_counter=keysig_counter,
        timesig_counter=timesig_counter,
        full=args.full,
    )


if __name__ == "__main__":
    main()
