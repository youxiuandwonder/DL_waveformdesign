"""Read the active Codex app server's 300-minute allowance when available."""

import json
import os
from pathlib import Path
import subprocess
import sys


def executable():
    configured=os.environ.get("V4_CODEX_EXE")
    if configured:
        return configured
    if not Path("/proc/sys/fs/binfmt_misc/WSLInterop").exists() and not os.environ.get("WSL_DISTRO_NAME"):
        return None
    path=subprocess.check_output([
        "powershell.exe","-NoProfile","-Command",
        "(Get-Command codex.exe -ErrorAction SilentlyContinue).Source",
    ],text=True,timeout=8,stderr=subprocess.DEVNULL).strip()
    return subprocess.check_output(["wslpath","-a",path],text=True,timeout=4).strip() if path else None


def once(cli):
    with subprocess.Popen(
          [cli,"app-server","--listen","stdio://"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
          stderr=subprocess.DEVNULL,text=True,encoding="utf-8") as p:
        def send(message):
            p.stdin.write(json.dumps(message)+"\n")
            p.stdin.flush()
        try:
            send(dict(id=1,method="initialize",params=dict(clientInfo=dict(name="ntn_v4_quota",version="1.0"))))
            for line in p.stdout:
                if json.loads(line).get("id")==1:
                    break
            send(dict(method="initialized"))
            send(dict(id=2,method="account/rateLimits/read"))
            for line in p.stdout:
                message=json.loads(line)
                if message.get("id")!=2:
                    continue
                data=message.get("result",{})
                selected=(data.get("rateLimitsByLimitId") or {}).get("codex") or data.get("rateLimits") or {}
                for name in ("primary","secondary"):
                    window=selected.get(name) or {}
                    if window.get("windowDurationMins")==300 and "usedPercent" in window:
                        return dict(remaining_percent=100-window["usedPercent"],
                                    resets_at_epoch=window.get("resetsAt"),window_minutes=300)
                break
        finally:
            p.terminate()
    return None


def read_quota():
    try:
        result=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--probe"],
                              capture_output=True,text=True,timeout=23,check=True)
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


if __name__=="__main__":
    try:
        path=executable()
        print(json.dumps(once(path) if path else None))
    except (OSError, ValueError, subprocess.SubprocessError):
        print("null")
