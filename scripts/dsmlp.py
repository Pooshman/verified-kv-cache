#!/usr/bin/env python3
"""Operate a task-owned DSMLP container through native SSH and kubectl."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT / ".tools" / "dsmlp"
IMAGE = "ghcr.io/ucsd-ets/scipy-ml-notebook@sha256:b1f4ef6419847c6e5f646323081bf0b3f5d6c5111b8cb49206489cc7ae1e78c4"
PROFILE = ". /etc/profile.d/dsmlp-login.sh; "


def read_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def save_state(value):
    LOCAL.mkdir(parents=True, exist_ok=True)
    temporary = LOCAL / "pod.next"
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(LOCAL / "pod.json")


def checked(args, **kwargs):
    return subprocess.run(args, check=True, text=True, **kwargs)


def connection(config):
    host = config.get("host", os.environ.get("DSMLP_HOST", ""))
    if not host or host.startswith("-") or any(c.isspace() for c in host):
        raise ValueError("Set DSMLP_HOST to your UCSD username@dsmlp-login.ucsd.edu.")
    control = config.get("control_path", str(Path.home() / ".ssh" / "dsmlp-%C"))
    return host, ["ssh", "-o", "ControlPath=" + control, "-o", "StrictHostKeyChecking=yes"]


def connect(ssh, host, config):
    if subprocess.run(ssh + ["-O", "check", host], capture_output=True).returncode == 0:
        print("DSMLP SSH connection is active.")
        return
    password = os.environ.pop("UCSD_VPN_PASSWORD", "").rstrip("\r\n")
    if not password and os.environ.get("VKV_DSMLP_CREDENTIAL_CHILD"):
        raise ValueError("The credential owner did not supply the UCSD password.")
    if not password and config.get("credential_command"):
        checked(config["credential_command"] + [sys.executable, str(Path(__file__).resolve()), "connect"],
                env={**os.environ, "VKV_DSMLP_CREDENTIAL_CHILD": "1"})
        return
    account = os.environ.pop("UCSD_VPN_USERNAME", "").strip()
    if password and account.split("@")[0] != host.split("@")[0]:
        raise ValueError("The credential owner supplied a different account; refusing authentication.")
    args = ssh + ["-o", "ControlMaster=auto", "-o", "ControlPersist=8h",
                  "-o", "ConnectTimeout=15", "-o", "NumberOfPasswordPrompts=1", "-fNT", host]
    if password:
        read_fd, write_fd = os.pipe()
        try:
            os.write(write_fd, password.encode() + b"\n")
        finally:
            os.close(write_fd)
        del password
        args = ["sshpass", "-d", str(read_fd)] + args
        print("Connecting with the UCSD credential owner. Duo may require approval.", flush=True)
        try:
            result = subprocess.run(args, pass_fds=(read_fd,), capture_output=True, timeout=180)
        finally:
            os.close(read_fd)
        if result.returncode:
            raise ValueError("UCSD SSH authentication failed; provider output was not retained.")
    else:
        checked(args)
    checked(ssh + ["-O", "check", host])


def remote(ssh, host, args, capture=False, input=None):
    return checked(ssh + ["-o", "BatchMode=yes", host, PROFILE + "exec " + shlex.join(args)],
                   capture_output=capture, input=input)


def pod_info(ssh, host, state):
    columns = "UID:.metadata.uid,OWNER:.metadata.labels.vkv-owner,PHASE:.status.phase,NODE:.spec.nodeName"
    result = remote(ssh, host, ["kubectl", "get", "pod", state["name"], "--ignore-not-found",
                               "-o", "custom-columns=" + columns, "--no-headers"], capture=True)
    if not result.stdout.strip():
        return None
    uid, owner, phase, node = result.stdout.split()
    if owner != state["owner"] or (state.get("uid") and state["uid"] != uid):
        raise ValueError("Pod identity differs from this checkout's recorded allocation; refusing access.")
    return {**state, "uid": uid, "phase": phase, "node": node}


def owned_pod(ssh, host):
    state = read_json(LOCAL / "pod.json", None)
    if not state:
        raise ValueError("No recorded allocation. Run start first.")
    current = pod_info(ssh, host, state)
    if current is None:
        raise ValueError("The recorded allocation has ended. Run stop to clear it, then start.")
    return current


def wait_ready(ssh, host, state):
    remote(ssh, host, ["kubectl", "wait", "--for=condition=Ready", "pod/" + state["name"], "--timeout=180s"])


def execute(ssh, host, state, args, input=None):
    return remote(ssh, host, ["kubectl", "exec", "-i", state["name"], "--", *args], input=input)


def sync_source(ssh, host, state):
    dirty = checked(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True).stdout
    if dirty:
        raise ValueError("Commit or preserve local changes before syncing. Only committed Git history is transferred.")
    head = checked(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True).stdout.strip()
    destination = ".tools/dsmlp/incoming-" + uuid.uuid4().hex + ".bundle"
    remote(ssh, host, ["mkdir", "-p", "verified-kv-cache/.tools/dsmlp"])
    try:
        with tempfile.TemporaryDirectory(prefix="vkv-sync-") as directory:
            bundle = Path(directory) / "source.bundle"
            checked(["git", "-C", str(ROOT), "bundle", "create", str(bundle), "HEAD"])
            with bundle.open() as stream:
                checked(ssh + ["-o", "BatchMode=yes", host,
                               "cat > " + shlex.quote("verified-kv-cache/" + destination)], stdin=stream)
        script = """set -euo pipefail
    cd "$HOME/verified-kv-cache"
    bundle=$2
    trap 'rm -f -- "$bundle"' EXIT
    test -z "$(git status --porcelain)" || { echo 'Remote checkout has changes; refusing to overwrite.' >&2; exit 1; }
    git bundle verify "$bundle"
    git fetch "$bundle" HEAD
    git merge --ff-only FETCH_HEAD
    test "$(git rev-parse HEAD)" = "$1"
    git status --short
    """
        execute(ssh, host, state, ["bash", "-c", script, "sync", head, destination])
    finally:
        remote(ssh, host, ["rm", "-f", "verified-kv-cache/" + destination])
    print("Synced committed source " + head + "; credentials and local tools were not transferred.")


def pull_source(ssh, host, state):
    dirty = checked(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True).stdout
    if dirty:
        raise ValueError("Local checkout has changes; refusing to overwrite them.")
    source = ".tools/dsmlp/outgoing-" + uuid.uuid4().hex + ".bundle"
    script = """set -euo pipefail
cd "$HOME/verified-kv-cache"
test -z "$(git status --porcelain)" || { echo 'Commit or preserve remote source changes first.' >&2; exit 1; }
mkdir -p .tools/dsmlp
git bundle create "$1" HEAD
"""
    try:
        execute(ssh, host, state, ["bash", "-c", script, "pull", source])
        with tempfile.TemporaryDirectory(prefix="vkv-pull-") as directory:
            bundle = Path(directory) / "source.bundle"
            with bundle.open("wb") as stream:
                checked(ssh + ["-o", "BatchMode=yes", host,
                               "cat " + shlex.quote("verified-kv-cache/" + source)], stdout=stream)
            checked(["git", "-C", str(ROOT), "bundle", "verify", str(bundle)])
            checked(["git", "-C", str(ROOT), "fetch", str(bundle), "HEAD"])
            checked(["git", "-C", str(ROOT), "merge", "--ff-only", "FETCH_HEAD"])
    finally:
        remote(ssh, host, ["rm", "-f", "verified-kv-cache/" + source])
    print("Retrieved committed campus source; local machine settings and uncommitted work were preserved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("connect", "status", "stop", "sync", "pull"):
        sub.add_parser(name)
    start = sub.add_parser("start")
    start.add_argument("--cpu", action="store_true", help="Request CPU-only resources.")
    run = sub.add_parser("run")
    run.add_argument("command", nargs=argparse.REMAINDER)
    check = sub.add_parser("check")
    check.add_argument("kind", choices=("host", "docs", "flux", "gpu", "all"), default="all", nargs="?")
    args = parser.parse_args()
    config = read_json(LOCAL / "config.json", {})
    host, ssh = connection(config)
    if args.action == "connect":
        connect(ssh, host, config)
        return
    active = subprocess.run(ssh + ["-O", "check", host], capture_output=True).returncode == 0
    if not active:
        if args.action == "status":
            print(json.dumps({"connected": False, "next": "connect"}))
            return
        raise ValueError("SSH connection is not active. Run connect; UCSD may require Duo approval.")
    state = read_json(LOCAL / "pod.json", None)
    if args.action == "status":
        current = pod_info(ssh, host, state) if state else None
        guarantee = None
        if current:
            events = remote(ssh, host, ["kubectl", "get", "events", "--field-selector",
                            "involvedObject.uid=" + current["uid"] + ",reason=RuntimeGuaranteed",
                            "-o", "jsonpath={.items[*].message}"], capture=True)
            guarantee = events.stdout.strip() or None
        print(json.dumps({"connected": True, "pod": current, "gpu_guarantee": guarantee}, indent=2))
    elif args.action == "start":
        if state:
            raise ValueError("An allocation is already recorded. Inspect status or stop it before starting another.")
        owner = uuid.uuid4().hex[:12]
        state = {"name": "vkv-" + owner, "owner": owner, "uid": None}
        save_state(state)
        launch = ["/opt/launch-sh/bin/launch-scipy-ml.sh", "-B", "-N", state["name"],
                  "-c", "4", "-m", "16", "-i", config.get("image", IMAGE), "-l", "vkv-owner=" + owner]
        if not args.cpu:
            launch += ["-g", "1", "-l", "gpu-class=medium"]
        launch += ["--", "/bin/sleep", "21600"]
        remote(ssh, host, launch)
        current = pod_info(ssh, host, state)
        if current is None:
            raise ValueError("Launcher returned without the requested pod. Inspect status before retrying.")
        save_state(current)
        print(json.dumps(current, indent=2))
    elif args.action == "stop":
        if not state:
            print("No allocation is recorded.")
            return
        current = pod_info(ssh, host, state)
        if current:
            remote(ssh, host, ["kubectl", "delete", "pod", state["name"], "--wait=true", "--timeout=60s"])
        if pod_info(ssh, host, state) is not None:
            raise ValueError("Pod still exists; retaining its allocation record.")
        (LOCAL / "pod.json").unlink()
        print("Allocation removed; persistent home and source were preserved.")
    else:
        state = owned_pod(ssh, host)
        wait_ready(ssh, host, state)
        if args.action == "sync":
            sync_source(ssh, host, state)
        elif args.action == "pull":
            pull_source(ssh, host, state)
        elif args.action == "run":
            command = args.command[1:] if args.command[:1] == ["--"] else args.command
            if not command:
                raise ValueError("Supply a command after run --.")
            execute(ssh, host, state, command)
        else:
            commands = {"host": "bash scripts/check-host.sh", "docs": "python3 scripts/check-docs.py",
                        "flux": "bash scripts/check-flux.sh", "gpu": "bash scripts/check-gpu.sh"}
            selected = list(commands) if args.kind == "all" else [args.kind]
            script = 'set -euo pipefail\ncd "$HOME/verified-kv-cache"\nexport CARGO_TARGET_DIR=/tmp/vkv-build\nexport CARGO_BUILD_JOBS=4\n'
            script += "\n".join(commands[name] for name in selected)
            execute(ssh, host, state, ["bash", "-c", script])


if __name__ == "__main__":
    try:
        LOCAL.mkdir(parents=True, exist_ok=True)
        with (LOCAL / "operation.lock").open("a") as lock:
            if not os.environ.get("VKV_DSMLP_CREDENTIAL_CHILD"):
                fcntl.flock(lock, fcntl.LOCK_EX)
            main()
    except (ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
