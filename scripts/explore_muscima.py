"""MUSCIMA++ v2.0 exploration: statistics, v1 candidate identification, previews.

Usage:
    python scripts/explore_muscima.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

from ohmr.data.muscima import (
    V1_ALLOWLIST,
    classify_staff,
    crop_staff_strip,
    find_staves,
    iter_pages,
    nodes_in_staff,
)

ANN_DIR = Path("data/muscima_pp_full/v2.0/data/annotations")
IMG_DIR = Path("data/muscima_pp_full/v2.0/data/images")
OUT_DIR = Path("outputs")

# Notehead histogram bin labels
_NH_BINS = ["0", "1-5", "6-15", "16-30", "31-60", "61+"]


def _nh_bin(n: int) -> int:
    if n == 0:
        return 0
    if n <= 5:
        return 1
    if n <= 15:
        return 2
    if n <= 30:
        return 3
    if n <= 60:
        return 4
    return 5


def _rejection_reasons(clf: dict) -> list[str]:
    reasons = []
    if clf["clef_class"] != "gClef":
        reasons.append(f"clef={clf['clef_class']}")
    if clf["has_chord"]:
        reasons.append("has_chord")
    if clf["has_grace"]:
        reasons.append("has_grace")
    if clf["has_tuplet"]:
        reasons.append("has_tuplet")
    if clf["has_trill_or_ornament"]:
        reasons.append("has_trill_or_ornament")
    if clf["n_noteheads"] < 2:
        reasons.append(f"n_noteheads={clf['n_noteheads']}")
    outside = [c for c in clf["unique_classes"] if c not in V1_ALLOWLIST]
    if outside:
        reasons.append(f"outside_allowlist={outside[:3]}")
    return reasons


def _draw_notehead_boxes(strip: np.ndarray, content_nodes: list, staff_top_offset: int) -> np.ndarray:
    """Return RGB image with red notehead bounding boxes drawn."""
    rgb = cv2.cvtColor(strip, cv2.COLOR_GRAY2RGB)
    pad_top = max(0, content_nodes[0].top - staff_top_offset) if content_nodes else 0  # not used directly
    for n in content_nodes:
        if n.class_name not in ("noteheadFull", "noteheadHalf"):
            continue
        t = n.top - staff_top_offset
        b = n.bottom - staff_top_offset
        l = n.left
        r = n.right
        if b < 0 or t >= strip.shape[0]:
            continue
        t = max(0, t)
        b = min(strip.shape[0] - 1, b)
        cv2.rectangle(rgb, (l, t), (r, b), (220, 30, 30), 2)
    return rgb


def _load_page_image(page_id: str) -> np.ndarray | None:
    img_path = IMG_DIR / f"{page_id}.png"
    if not img_path.exists():
        return None
    return cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)


def _strip_top_offset(staff_node, padding_ratio: float = 0.4) -> int:
    staff_height = staff_node.bottom - staff_node.top
    pad = int(padding_ratio * staff_height)
    return max(0, staff_node.top - pad)


def _make_preview_grid(
    entries: list[tuple],  # (label, strip_rgb)
    out_path: Path,
    target_height: int = 96,
) -> None:
    """Save a vertical grid of staff-strip images with labels."""
    n = len(entries)
    if n == 0:
        return

    fig, axes = plt.subplots(n, 1, figsize=(22, n * 1.4))
    if n == 1:
        axes = [axes]

    for ax, (label, strip) in zip(axes, entries):
        # Resize to target_height
        h, w = strip.shape[:2]
        if h > 0 and w > 0:
            scale = target_height / h
            new_w = max(1, int(w * scale))
            resized = cv2.resize(strip, (new_w, target_height), interpolation=cv2.INTER_AREA)
        else:
            resized = strip
        ax.imshow(resized, aspect="auto")
        ax.set_title(label, fontsize=8, loc="left", pad=2)
        ax.axis("off")

    plt.tight_layout(pad=0.4)
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    all_records: list[dict] = []
    total_pages = 0
    total_staves = 0
    class_counter: Counter = Counter()
    nh_bins = [0] * 6
    has_chord_n = has_grace_n = has_tuplet_n = has_trill_n = 0
    clef_counter: Counter = Counter()
    v1_candidates: list[dict] = []
    non_candidates: list[dict] = []

    # classes in near-v1 staves (pass everything except allowlist) but not in allowlist
    near_v1_outside_allowlist: Counter = Counter()

    print("Scanning MUSCIMA++ annotations...")
    for page_id, nodes in iter_pages(ANN_DIR):
        total_pages += 1
        staves = find_staves(nodes)

        for staff_idx, staff in enumerate(staves):
            total_staves += 1
            content = nodes_in_staff(staff, nodes)
            clf = classify_staff(staff, content)

            # Accumulate class counts
            class_counter.update(n.class_name for n in content)

            # Notehead histogram
            nh_bins[_nh_bin(clf["n_noteheads"])] += 1

            # Boolean feature counts
            if clf["has_chord"]:
                has_chord_n += 1
            if clf["has_grace"]:
                has_grace_n += 1
            if clf["has_tuplet"]:
                has_tuplet_n += 1
            if clf["has_trill_or_ornament"]:
                has_trill_n += 1
            clef_counter[clf["clef_class"]] += 1

            record = {
                "page_id": page_id,
                "staff_idx": staff_idx,
                "bbox": {
                    "top": staff.top,
                    "left": staff.left,
                    "bottom": staff.bottom,
                    "right": staff.right,
                },
                "classification": clf,
            }
            all_records.append(record)

            if clf["is_v1_candidate"]:
                v1_candidates.append(
                    {"record": record, "staff": staff, "content": content, "page_id": page_id}
                )
            else:
                non_candidates.append(
                    {"record": record, "staff": staff, "content": content, "page_id": page_id, "clf": clf}
                )

            # Near-v1 check (passes everything except allowlist)
            near_v1 = (
                clf["clef_class"] == "gClef"
                and not clf["has_chord"]
                and not clf["has_grace"]
                and not clf["has_tuplet"]
                and not clf["has_trill_or_ornament"]
                and clf["n_noteheads"] >= 2
            )
            if near_v1 and not clf["is_v1_candidate"]:
                for cls in clf["unique_classes"]:
                    if cls not in V1_ALLOWLIST:
                        near_v1_outside_allowlist[cls] += 1

    # ------------------------------------------------------------------
    # Print summary report
    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("MUSCIMA++ v2.0 Exploration Summary")
    print("=" * 60)
    print(f"Total pages:         {total_pages}")
    print(f"Total staves:        {total_staves}")
    print(f"Mean staves/page:    {total_staves / max(total_pages, 1):.2f}")
    print()

    print("Notehead count distribution per staff:")
    for label, count in zip(_NH_BINS, nh_bins):
        bar = "#" * min(count // 2, 40)
        print(f"  {label:>6}: {count:4d}  {bar}")
    print()

    print("Feature counts:")
    print(f"  has_chord:              {has_chord_n:4d} / {total_staves}")
    print(f"  has_grace:              {has_grace_n:4d} / {total_staves}")
    print(f"  has_tuplet:             {has_tuplet_n:4d} / {total_staves}")
    print(f"  has_trill_or_ornament:  {has_trill_n:4d} / {total_staves}")
    print()

    print("Clef distribution:")
    for clef, count in sorted(clef_counter.items(), key=lambda x: -x[1]):
        print(f"  {clef:20s}: {count}")
    print()

    print(f"V1 candidate staves: {len(v1_candidates)} / {total_staves} "
          f"({100 * len(v1_candidates) / max(total_staves, 1):.1f}%)")
    print()

    print("Top 30 class names across all staves:")
    for cls, count in class_counter.most_common(30):
        print(f"  {cls:35s}: {count}")
    print()

    if near_v1_outside_allowlist:
        print("Classes in near-v1 staves (fail ONLY allowlist check):")
        for cls, count in near_v1_outside_allowlist.most_common():
            print(f"  {cls:35s}: {count} staves")
    else:
        print("Classes in near-v1 staves outside allowlist: none")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Save JSONL
    # ------------------------------------------------------------------
    jsonl_path = OUT_DIR / "muscima_exploration.jsonl"
    with open(jsonl_path, "w") as f:
        for rec in all_records:
            # unique_classes is a list of strings — JSON-serialisable
            f.write(json.dumps(rec) + "\n")
    print(f"\nSaved {len(all_records)} staff records to {jsonl_path}")

    # ------------------------------------------------------------------
    # Candidates preview (12 staves spread across writers)
    # ------------------------------------------------------------------
    # Pick one candidate per writer, up to 12
    writer_seen: set[str] = set()
    selected_cands: list[dict] = []
    for entry in v1_candidates:
        # Extract writer id from page_id e.g. CVC-MUSCIMA_W-01_N-10_D-ideal -> W-01
        pid = entry["page_id"]
        writer = pid.split("_")[1] if "_" in pid else pid
        if writer not in writer_seen:
            writer_seen.add(writer)
            selected_cands.append(entry)
        if len(selected_cands) >= 12:
            break
    # If fewer than 12 writers with candidates, fill from remaining candidates
    if len(selected_cands) < 12:
        for entry in v1_candidates:
            if entry not in selected_cands:
                selected_cands.append(entry)
            if len(selected_cands) >= 12:
                break

    cand_strips: list[tuple[str, np.ndarray]] = []
    for entry in selected_cands:
        img = _load_page_image(entry["page_id"])
        if img is None:
            continue
        staff = entry["staff"]
        content = entry["content"]
        strip = crop_staff_strip(img, staff)
        top_off = _strip_top_offset(staff)
        rgb = _draw_notehead_boxes(strip, content, top_off)
        label = f"{entry['page_id']} | n_noteheads={entry['record']['classification']['n_noteheads']}"
        cand_strips.append((label, rgb))

    _make_preview_grid(cand_strips, OUT_DIR / "muscima_candidates_preview.png")

    # ------------------------------------------------------------------
    # Non-candidates preview (6 staves with varied rejection reasons)
    # ------------------------------------------------------------------
    reason_buckets: dict[str, dict] = {}
    for entry in non_candidates:
        clf = entry["clf"]
        if clf["n_noteheads"] < 1:
            continue
        reasons = _rejection_reasons(clf)
        if not reasons:
            continue
        bucket_key = reasons[0]
        if bucket_key not in reason_buckets:
            reason_buckets[bucket_key] = entry

    # pick up to 6 diverse non-candidates
    selected_nonc = list(reason_buckets.values())[:6]
    if len(selected_nonc) < 6:
        for entry in non_candidates:
            if entry not in selected_nonc and entry["clf"]["n_noteheads"] >= 1:
                selected_nonc.append(entry)
            if len(selected_nonc) >= 6:
                break

    nonc_strips: list[tuple[str, np.ndarray]] = []
    for entry in selected_nonc:
        img = _load_page_image(entry["page_id"])
        if img is None:
            continue
        staff = entry["staff"]
        content = entry["content"]
        clf = entry["clf"]
        strip = crop_staff_strip(img, staff)
        top_off = _strip_top_offset(staff)
        rgb = _draw_notehead_boxes(strip, content, top_off)
        reasons_str = ", ".join(_rejection_reasons(clf)[:3])
        label = f"{entry['page_id']} | REJECTED: {reasons_str}"
        nonc_strips.append((label, rgb))

    _make_preview_grid(nonc_strips, OUT_DIR / "muscima_noncandidates_preview.png")


if __name__ == "__main__":
    main()
