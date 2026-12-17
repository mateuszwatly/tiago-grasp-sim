"""Show procedural training performance from completed JSON reports, without Isaac or PyTorch."""
import argparse
from pathlib import Path
import json


RECORDINGS = Path(__file__).resolve().parents[1] / "recordings"


def read(path):
    return json.loads(path.read_text())


def ratio(rows, key):
    if not rows:
        return "-"
    return f"{sum(bool(t[key]) for t in rows)}/{len(rows)}"


def breakdown(label, rows):
    print(f"\n{label}")
    print(f"{'Target':<18} {'Verified':>10} {'Held':>10} {'Transport':>10} {'Drops':>10}")
    for target in sorted({r["target"] for r in rows}):
        group = [r for r in rows if r["target"] == target]
        print(f"{target:<18}", " ".join(f"{ratio(group,k):>10}" for k in
                                       ("verified_load", "held", "success", "dropped")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--procedural", nargs="?", type=int, const=810205, default=810205, metavar="SEED",
                        help="Show the procedural run for this seed (default 810205)")
    seed = parser.parse_args().procedural
    run = f"procedural_rl_{seed}"
    updates = RECORDINGS / run / "updates"
    print(f"Run {run}")
    train = sorted(updates.glob("train_*.json"))
    if train:
        last = read(train[-1])
        focus = last["focus"]
        print(f"Training update {last['update']}   Focus level {focus['level']}   "
              f"{focus['rate']:.1%} over {focus['samples']} scenes   Goal {focus['threshold']:.0%}")
    else:
        print("No completed training update yet.")

    panels = sorted(updates.glob("selection_*.json"))
    if panels:
        print("\nFixed selection panel — completed transports")
        print(f"{'Update':>6} {'Groceries':>10} {'Dishware':>10} {'Apple':>10} {'Banana':>10} {'Bowls':>10}")
        for path in sorted(set(panels[:1] + panels[-6:])):
            panel = read(path)
            rows = panel["trials"]
            groups = [[r for r in rows if r["family"] == f] for f in ("groceries", "dishware")]
            groups.extend([r for r in rows if r["target"] == t] for t in ("apple", "banana"))
            groups.append([r for r in rows if r["target"].endswith("bowl")])
            print(f"{panel['update']:>6}", " ".join(f"{ratio(g,'success'):>10}" for g in groups))

    if train:
        window = train[-24:]
        rows = [r for path in window for r in read(path)["trials"]
                if r["candidate"] == r["preferred_candidate"]]
        breakdown(f"Preferred training grasps over {len(window)} updates", rows)
        print(f"\nReplay queue {last['replay_size']}   Replayed scenes {sum(r['replayed'] for r in rows)}/{len(rows)}")
        print("Preferred transports by layout")
        for layout in sorted({r["scene"]["layout"] for r in rows}):
            group = [r for r in rows if r["scene"]["layout"] == layout]
            print(f"{layout:<18} {ratio(group, 'success'):>10}")
    for prefix, label in (("eval", "Fresh bowl scenes"), ("audit", "Independent audit")):
        files = sorted(updates.glob(prefix + "_*.json"))
        if files:
            panel = read(files[-1])
            breakdown(f"{label} at update {panel['update']}", panel["trials"])


if __name__ == "__main__":
    main()
