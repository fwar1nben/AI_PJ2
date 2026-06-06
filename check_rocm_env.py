import shutil
import subprocess


def run(command):
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def main():
    rocminfo = shutil.which("rocminfo")
    if rocminfo is None:
        print("rocminfo: missing")
    else:
        code, stdout, stderr = run([rocminfo])
        print(f"rocminfo: {'ok' if code == 0 else 'failed'}")
        for line in stdout.splitlines():
            if "Marketing Name:" in line or "Name:" in line:
                print(line.strip())
        if code != 0 and stderr:
            print(stderr)

    try:
        import torch
    except ImportError as exc:
        print(f"torch: missing ({exc})")
        raise SystemExit(1)

    print(f"torch: {torch.__version__}")
    print(f"cuda_available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device_name: {torch.cuda.get_device_name(0)}")
        print(f"device_count: {torch.cuda.device_count()}")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
