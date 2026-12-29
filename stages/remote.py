"""SSH transport using the user's SSH configuration."""

import shlex
import subprocess
import uuid
import tempfile
import shutil
from pathlib import Path


def remote_command(args, command):
    if not args.remote_dir:
        raise ValueError("--remote-dir is required with --ssh")
    if args.ssh.startswith("-"):
        raise ValueError("Invalid SSH host")
    return "cd " + shlex.quote(args.remote_dir) + " && exec " + shlex.join(command)


def infer_remote(args):
    job = "outputs/ssh-" + uuid.uuid4().hex
    subprocess.run(
        ["ssh", args.ssh, remote_command(args, ["mkdir", "-p", job + "/inputs"])],
        check=True,
    )
    inputs = []
    for index, source in enumerate(args.input):
        dest = f"{job}/inputs/{index}_{Path(source).name}"
        subprocess.run(
            [
                "scp",
                "-O",
                "-r",
                str(Path(source).resolve()),
                args.ssh + ":" + shlex.quote(args.remote_dir + "/" + dest),
            ],
            check=True,
        )
        inputs.append(dest)
    command = [
        args.remote_python,
        "scripts/infer.py",
        "--input",
        *inputs,
        "--output",
        job + "/result",
    ]
    for key, value in vars(args).items():
        if (
            key in {"input", "output", "ssh", "remote_dir", "remote_python"}
            or value is None
        ):
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if key == "dynamic":
                if value:
                    command.append(flag)
            else:
                command.append(flag if value else "--no-" + key.replace("_", "-"))
        elif isinstance(value, list):
            command.extend([flag, *value])
        else:
            command.extend([flag, str(value)])
    subprocess.run(["ssh", args.ssh, remote_command(args, command)], check=True)
    download_results(args, job)


def download_results(args, job):
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".stages-download-", dir=destination.parent
    ) as directory:
        subprocess.run(
            [
                "scp",
                "-O",
                "-r",
                args.ssh + ":" + shlex.quote(args.remote_dir + "/" + job + "/result"),
                directory,
            ],
            check=True,
        )
        staged = Path(directory) / "result"
        if destination.exists():
            shutil.copytree(staged, destination, dirs_exist_ok=True)
        else:
            shutil.move(str(staged), str(destination))
