"""Run one robot episode on a sim spec and save a GIF of the live camera plus report.json.

Usage:
  python scripts/run_agent.py --spec fixtures/sim_spec_example.json --mock
  python scripts/run_agent.py --spec fixtures/sim_spec_example.json --slip 0.2 --seed 3   # real Gemma
Output: outputs/run_<spec name>/run.gif, report.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")  # before tidybot.brain (it reads COORD_FORMAT at import time)

from PIL import Image  # noqa: E402

from tidybot import brain as brains  # noqa: E402
from tidybot.agent import run_episode  # noqa: E402
from tidybot.sim import Sim  # noqa: E402

GIF_SIZE = (320, 240)
GIF_MAX_FRAMES = 300  # a full 10-step episode makes ~2300 live frames; keep the GIF around 10 MB


def save_gif(frames, path, fps=15):
    if not frames:
        return 0
    if len(frames) > GIF_MAX_FRAMES:
        idx = sorted(set(round(i * (len(frames) - 1) / (GIF_MAX_FRAMES - 1)) for i in range(GIF_MAX_FRAMES)))
        frames = [frames[i] for i in idx]
    ims = [Image.fromarray(f).resize(GIF_SIZE, Image.BILINEAR) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return len(ims)


def run(spec_path, mock=True, slip=0.2, seed=0, out_dir=None, frame_every=None, verbose=True, max_retries=2):
    """-> (report, out_dir). frame_every: physics steps between GIF frames (None: the live rate, 20 per sim second)."""
    spec_path = Path(spec_path)
    spec = json.loads(spec_path.read_text())
    out_dir = Path(out_dir or ROOT / "outputs" / f"run_{spec_path.stem}")
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    t = time.monotonic()
    sim = Sim.from_spec(spec, slip_prob=slip, seed=seed, on_frame=frames.append, frame_every=frame_every,
                        live_size=(480, 360))
    try:
        frames.append(sim.render(sim.live_camera, 480, 360))
        brain = brains.MockBrain(sim, seed=seed) if mock else brains.GemmaBrain()

        def on_event(e):
            if verbose and e["type"] == "step":
                print(f"  [{e['status']:7s}] #{e['order']} {e['text']} (attempt {e['attempt']})"
                      + (f": {e['reason']}" if e.get("reason") and e["status"] != "running" else ""), flush=True)

        report = run_episode(sim, brain, spec, on_event=on_event, max_retries=max_retries)
        frames.append(sim.render(sim.live_camera, 480, 360))
        Image.fromarray(sim.render("overhead")).save(out_dir / "final_overhead.png")
    finally:
        sim.close()
    report["seed"], report["slip_prob"] = seed, slip
    report["gif_frames"] = save_gif(frames, out_dir / "run.gif")
    report["total_time_s"] = round(time.monotonic() - t, 1)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report, out_dir


def summary(report):
    return (f"moved {len(report['moved'])}, failed {len(report['failed'])}, skipped {len(report['skipped'])}, "
            f"left {len(report['left'])}, retries {report['retries']}, spilled {report['spilled_balls']}/"
            f"{report['total_balls']} balls, broken {report['broken'] or 'none'}, "
            f"gemma calls {report['gemma_calls']}, model {report['model']}, {report['wall_time_s']} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--mock", action="store_true", help="ground-truth brain instead of Gemma")
    ap.add_argument("--slip", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    report, out_dir = run(args.spec, mock=args.mock, slip=args.slip, seed=args.seed, out_dir=args.out)
    print(summary(report))
    if report["failed"]:
        print("failed:", ", ".join(report["failed"]))
    print("saved", out_dir / "run.gif", "and", out_dir / "report.json")


if __name__ == "__main__":
    main()
