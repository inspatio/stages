#!/usr/bin/env python3
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse


def main():
    p = argparse.ArgumentParser(
        description="Start the persistent STAGEs web application"
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--ssh")
    p.add_argument("--ssh-identity", type=Path, help="SSH private key file")
    p.add_argument("--ssh-port", type=int, default=22, help="SSH server port")
    p.add_argument("--remote-dir")
    p.add_argument("--remote-python", default="python")
    a = p.parse_args()
    if a.ssh:
        import subprocess
        import re
        from stages.remote import remote_command

        ssh_options = ["-p", str(a.ssh_port)]
        if a.ssh_identity is not None:
            ssh_options += [
                "-i",
                str(a.ssh_identity.expanduser()),
                "-o",
                "IdentitiesOnly=yes",
            ]
        cmd = remote_command(
            a,
            [
                a.remote_python,
                "-u",
                "scripts/serve.py",
                "--device",
                a.device,
                "--host",
                a.host,
                "--port",
                str(a.port),
            ],
        )
        print(
            "Starting the remote STAGEs service; waiting for initialization. "
            "Open the page after 'Uvicorn running' appears.",
            flush=True,
        )
        process = subprocess.Popen(
            [
                "ssh",
                *ssh_options,
                "-tt",
                "-o",
                "ExitOnForwardFailure=yes",
                "-L",
                f"127.0.0.1:{a.port}:127.0.0.1:{a.port}",
                a.ssh,
                cmd,
            ],
            stderr=subprocess.PIPE,
            text=True,
        )
        # Existing browser tabs can poll the tunnel before Uvicorn is listening.
        # Suppress only that repeated SSH diagnostic; keep all other errors.
        refused = re.compile(
            r"channel \d+: open failed: connect failed: Connection refused"
        )
        try:
            for line in process.stderr:
                if not refused.fullmatch(line.strip()):
                    print(line, end="", file=sys.stderr, flush=True)
            returncode = process.wait()
        finally:
            process.stderr.close()
            if process.poll() is None:
                process.terminate()
                process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, process.args)
        return
    os.environ["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    )
    print(f"Starting STAGEs on {a.device}; initializing web dependencies…", flush=True)
    import uvicorn
    from stages.web import create_app

    uvicorn.run(create_app(a.device), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
