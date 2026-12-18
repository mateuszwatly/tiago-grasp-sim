"""One bounded watcher for TIAGo run 810208. Run only from its separate backup clone."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import traceback
import zipfile

HERE = Path(__file__).resolve().parent
BRANCH = "training/810208"
RUN = "procedural_rl_810208"
LOGIN = ["org.freedesktop.login1", "/org/freedesktop/login1", "org.freedesktop.login1.Manager"]
FILES = ["latest.pt", "best.pt", "best_groceries.pt", "best_dishware.pt",
         "updates/train_*.json", "updates/eval_*.json", "updates/selection_*.json",
         "updates/audit_*.json", "isaac_*/physical.json", "isaac_*/events.jsonl",
         "isaac_*/config.json"]


def command(*args, timeout=30):
    return subprocess.run(args, cwd=HERE, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if args[:2] == ("docker", "logs") else None,
                          text=True, timeout=timeout).stdout.strip()


def git(*args):
    return command("git", *args, timeout=180)


def copy_artifact(root, path):
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"Unexpected artifact {path}")
    dest = HERE / "snapshots" / path.relative_to(root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and path.suffix not in (".pt", ".jsonl") and dest.stat().st_mtime_ns == path.stat().st_mtime_ns:
        return
    temp = dest.with_suffix(".partial")
    shutil.copy2(path, temp)
    if path.suffix == ".pt":
        with zipfile.ZipFile(temp) as model:
            if model.testzip() is not None:
                raise ValueError(f"Corrupt checkpoint {path}")
    if path.suffix == ".json":
        json.loads(temp.read_bytes())
    temp.replace(dest)


def snapshot(args, status):
    if git("branch", "--show-current") != BRANCH:
        raise RuntimeError("Backup clone is on the wrong branch")
    run = args.root / "recordings" / RUN
    latest = run / "latest.pt"
    before = latest.stat().st_ino
    for pattern in FILES:
        for path in run.glob(pattern):
            copy_artifact(args.root, path)
    if before != latest.stat().st_ino:
        raise RuntimeError("Checkpoint changed during copy, retrying")
    if not (HERE / "snapshots" / "recordings" / RUN / "latest.pt").is_file():
        raise RuntimeError("Missing latest checkpoint")
    logs = command("docker", "logs", args.container, timeout=60)
    # Exclude simulator startup, environment dumps and unrelated stderr.
    lines = [line for line in logs.splitlines() if line.startswith(
        ("Physical grasp ", "PPO update ", "Advancing mixed focus ", "selection ", "eval ", "audit "))]
    folder = HERE / "snapshots" / "recordings" / RUN
    (folder / "progress.log").write_text("\n".join(lines)+"\n")
    updates = [int(x) for x in re.findall(r"^PPO update (\d+) ", logs, re.M)]
    update = max(updates, default=0)
    (folder / "status.json").write_text(json.dumps(dict(status=status, last_logged_update=update,
        planned_updates=500), indent=2)+"\n")
    git("add", "-f", "--", "snapshots")
    if git("diff", "--cached", "--name-only"):
        git("commit", "-qm", f"Save TIAGo 810208 through update {update} ({status})")
    ref = "refs/heads/" + BRANCH
    git("push", "origin", "HEAD:"+ref)
    head = git("rev-parse", "HEAD")
    if git("ls-remote", "--exit-code", "origin", ref).split()[0] != head:
        raise RuntimeError("GitHub did not confirm the pushed commit")
    print(f"Verified {head} on GitHub, {status}, update {update}", flush=True)
    return update


def state(args):
    return json.loads(command("docker", "inspect", "-f", "{{json .State}}", args.container))


def scheduled(deadline):
    return command("busctl", "get-property", *LOGIN, "ScheduledShutdown") == f'(st) "poweroff" {deadline*1000000}'


def watch(args):
    run = args.root / "recordings" / RUN
    next_push = 0
    last_level = None
    requested = False
    while time.time() < args.deadline:
        try:
            s = state(args)
            active = s["Running"]
            # Reserve 45 minutes for the current batch, audit and final transfer.
            if active and not requested and time.time() >= args.deadline-2700 and scheduled(args.deadline):
                command("docker", "exec", args.container, "sh", "-c",
                        'kill -TERM "$(pgrep -P 1 -x python3)"')
                requested = True
                next_push = 0
                print("Requested graceful stop before power-off", flush=True)
            reports = sorted((run/"updates").glob("train_*.json"))
            level = 0
            if reports:
                focus = json.loads(reports[-1].read_bytes())["focus"]
                # The last report names the level just attempted. Trigger on its
                # passing window, without waiting for the next update to finish.
                level = focus["level"]
                if level < 5 and focus["samples"] == 48 and focus["rate"] >= focus["threshold"]:
                    level += 1
            if not active or time.time() >= next_push or level != last_level:
                status = "running" if active else f"exited {s['ExitCode']}"
                update = snapshot(args, status)
                next_push, last_level = time.time()+3600, level
                if not active:
                    if state(args)["StartedAt"] != s["StartedAt"]:
                        continue
                    if s["ExitCode"] == 0 and update == 500 and scheduled(args.deadline):
                        at = min(args.deadline, int(time.time())+300)
                        if at < args.deadline:
                            command("busctl", "call", *LOGIN, "ScheduleShutdown", "st",
                                    "poweroff", str(at*1000000))
                            print(f"Final backup verified. Power-off scheduled for {time.ctime(at)}", flush=True)
                    return
            time.sleep(30)
        except Exception:
            traceback.print_exc()
            time.sleep(90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("container")
    parser.add_argument("deadline", type=int)
    args = parser.parse_args()
    args.root = args.root.resolve()
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    watch(args)
