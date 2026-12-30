"""Build on a trusted Linux Docker host. Only selected executables and runtime libraries are copied."""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile

PROGRAMS = """bash git grep sed awk find xargs cat head tail ls wc cut sort uniq tr tee env cp mv rm rmdir
mkdir pwd realpath diff cmp date printf stat file basename dirname ln readlink touch test sha256sum
du timeout chmod sleep gzip tar seq mktemp echo true false""".split()


def main():
    base = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}",
                                    "steward-perception-python:1"], text=True).strip()
    if not re.fullmatch("sha256:[a-f0-9]{64}", base):
        raise ValueError("Missing local perception image digest")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        binaries = root / "layer/bin"
        libs = root / "layer/lib"
        binaries.mkdir(parents=True)
        libs.mkdir()
        for name in [*PROGRAMS, "rg"]:
            src = shutil.which(name)
            if not src:
                if name in ("file", "rg", "cmp"):
                    continue
                raise ValueError("Missing executable " + name)
            shutil.copyfile(src, binaries / name)
            (binaries / name).chmod(0o755)
            info = subprocess.check_output(["ldd", src], text=True)
            for match in re.findall(r"=> (/\S+)", info):
                lib = Path(match)
                if lib.name != "libc.so.6":
                    shutil.copyfile(lib, libs / lib.name)
        for entry in ("native_box.py", "resident_guest.py"):
            shutil.copyfile(Path(__file__).with_name(entry), root / entry)
        (root / "Dockerfile").write_text(f"""FROM {base}
COPY layer/ /opt/tools/
COPY native_box.py /opt/native_box.py
COPY resident_guest.py /opt/resident_guest.py
USER 0
RUN ["/opt/runtime/bin/python","-I","-c","import os; os.symlink('/opt/tools/bin','/bin'); os.symlink('bash','/bin/sh'); os.symlink('/opt/runtime/bin/python','/bin/python'); os.symlink('python','/bin/python3')"]
ENV PATH=/bin:/opt/runtime/bin LD_LIBRARY_PATH=/opt/runtime/lib:/opt/tools/lib GIT_EXEC_PATH=/bin GIT_CONFIG_NOSYSTEM=1 HOME=/tmp PYTHONPATH=/work/src:/work PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GIT_AUTHOR_NAME=Evolver GIT_COMMITTER_NAME=Evolver GIT_AUTHOR_EMAIL=evolver@invalid GIT_COMMITTER_EMAIL=evolver@invalid GIT_AUTHOR_DATE=2025-01-01T00:00:00Z GIT_COMMITTER_DATE=2025-01-01T00:00:00Z
USER 65534:65534
WORKDIR /work
ENTRYPOINT ["/opt/runtime/bin/python","-I","/opt/native_box.py"]
""")
        subprocess.run(["docker", "build", "--network", "none", "--pull=false", "--quiet", "."],
                       cwd=root, check=True)


if __name__ == "__main__":
    main()
