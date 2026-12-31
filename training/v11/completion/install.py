"""Register a preflighted private worker with the logged-in user's launchd."""

import argparse
import os
import plistlib
import subprocess
from pathlib import Path

LABEL = "au.aisoc.escarpmentllm.v11.completion.dec28"


def install(post=False, dpo=False, expanded=False):
    task = "expanded" if expanded else "dpo" if dpo else "post" if post else "night"
    label = LABEL if task == "night" else f"{LABEL}.{task}"
    os.umask(0o077)
    root = Path.cwd()
    folder = Path(__file__).resolve().parent
    python = root / ".venv/bin/python"
    script = folder / (task + ".py")
    log = str(folder / (task + ".log"))
    args = [str(python), "-Bu", str(script)]
    subprocess.run([*args, "--register" if task != "night" else "--verify"], check=True)
    agent = Path.home() / "Library/LaunchAgents" / (label + ".plist")
    spec = dict(
        Label=label,
        RunAtLoad=True,
        StartInterval=120,
        Nice=10,
        WorkingDirectory=str(root),
        StandardOutPath=log,
        StandardErrorPath=log,
        ProgramArguments=["/usr/bin/caffeinate", "-i", *args],
        EnvironmentVariables=dict(
            MLX_ENABLE_TF32="0",
            OMP_NUM_THREADS="1",
            PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        ),
    )
    if agent.exists():
        if plistlib.loads(agent.read_bytes()) != spec:
            raise ValueError("Different agent already registered")
    else:
        with agent.open("xb") as f:
            plistlib.dump(spec, f)
    domain = f"gui/{os.getuid()}"
    if subprocess.run(
        ["launchctl", "print", f"{domain}/{label}"], capture_output=True, check=False
    ).returncode:
        subprocess.run(["launchctl", "bootstrap", domain, agent], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--post", action="store_true")
    mode.add_argument("--dpo", action="store_true")
    mode.add_argument("--expanded", action="store_true")
    install(**vars(parser.parse_args()))
