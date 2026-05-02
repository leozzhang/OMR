"""Smoke test: verifies the scaffold is wired up correctly end-to-end."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

KERN_SNIPPET = "**kern\n4c\n4d\n4e\n4f\n*-"

results: list[tuple[str, bool, str]] = []


def check(label: str, passed: bool, detail: str = "") -> None:
    results.append((label, passed, detail))
    status = "PASS" if passed else "FAIL"
    msg = f"[{status}] {label}"
    if detail:
        msg += f" — {detail}"
    print(msg)


# --------------------------------------------------------------------------- #
# Check 1: load config
# --------------------------------------------------------------------------- #
try:
    from ohmr.utils.config import load_config

    cfg = load_config(ROOT / "configs" / "default.yaml")
    batch_size = cfg["training"]["batch_size"]
    check("Config load", True, f"training.batch_size = {batch_size}")
except Exception as e:
    check("Config load", False, str(e))

# --------------------------------------------------------------------------- #
# Check 2: PyTorch + CUDA
# --------------------------------------------------------------------------- #
try:
    import torch

    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "N/A"
    detail = f"torch={torch.__version__}, cuda={cuda_ok}, gpu={gpu_name}"
    check("PyTorch / CUDA", cuda_ok, detail)
    if not cuda_ok:
        print("\nCUDA not available — stopping early. This is a system-level issue.")
        sys.exit(1)
except Exception as e:
    check("PyTorch / CUDA", False, str(e))
    sys.exit(1)

# --------------------------------------------------------------------------- #
# Check 3: dummy CNN on GPU
# --------------------------------------------------------------------------- #
try:
    import torch
    import torch.nn as nn

    device = torch.device("cuda")
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
    ).to(device)
    x = torch.randn(1, 3, 128, 512, device=device)
    with torch.no_grad():
        out = model(x)
    check("Dummy CNN forward", True, f"output shape = {tuple(out.shape)}")
except Exception as e:
    check("Dummy CNN forward", False, str(e))

# --------------------------------------------------------------------------- #
# Check 4: verovio → SVG
# --------------------------------------------------------------------------- #
try:
    import verovio

    tk = verovio.toolkit()
    tk.setInputFrom("humdrum")
    tk.loadData(KERN_SNIPPET)
    svg = tk.renderToSVG(1)
    out_path = OUTPUTS / "smoke_score.svg"
    out_path.write_text(svg, encoding="utf-8")
    size = out_path.stat().st_size
    check("verovio SVG render", size > 0, f"outputs/smoke_score.svg — {size} bytes")
except Exception as e:
    check("verovio SVG render", False, str(e))

# --------------------------------------------------------------------------- #
# Check 5: music21 → MIDI
# --------------------------------------------------------------------------- #
try:
    import music21

    score = music21.converter.parseData(KERN_SNIPPET, format="humdrum")
    midi_path = OUTPUTS / "smoke_score.mid"
    mf = music21.midi.translate.music21ObjectToMidiFile(score)
    mf.open(str(midi_path), "wb")
    mf.write()
    mf.close()
    size = midi_path.stat().st_size
    check("music21 MIDI write", size > 0, f"outputs/smoke_score.mid — {size} bytes")
except Exception as e:
    check("music21 MIDI write", False, str(e))

# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
print()
passed = sum(1 for _, ok, _ in results if ok)
total = len(results)
print(f"{'='*50}")
print(f"Result: {passed}/{total} checks passed")
if passed < total:
    sys.exit(1)
