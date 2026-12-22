"""Explicit installer. The generation worker never downloads or executes model code."""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
FLEX = "https://raw.githubusercontent.com/MaxtirError/FlexiCubes/815e075a2a400d06c48d94c347674344ed6ae5c5/"
FLEX_FILES = {
    "flexicubes.py": "fe443b5225680969c706644931a4f723e7137ce8007758c1870b6841af2d4238",
    "tables.py": "de9535d097dc7df266a8e8098efbe6f46d923287536d5f7f7ee924171267c442",
    "LICENSE.txt": "58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd",
}
SIMPLIFIER = ("https://files.pythonhosted.org/packages/24/94/7f74a1e687e3560163200d071036816712d2d6ab8a083b5f22af84f23012/"
              "fast_simplification-0.2.0-cp312-cp312-win_amd64.whl")
SIMPLIFIER_SHA = "ce22a6f015707eb1d6d431c4896a18eb15c5f3cbaf32533d90371ea1b06875ad"


def report(percent, message):
    print(json.dumps({"percent": min(100, round(percent, 1)), "message": message}), flush=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, path, sha, size=0, progress=None):
    tmp = path.with_suffix(path.suffix + ".part")
    if path.is_symlink() or tmp.is_symlink() or (tmp.exists() and tmp.stat().st_nlink != 1):
        raise ValueError("Caminho de instalação inválido.")
    if path.is_file() and (not size or path.stat().st_size == size) and digest(path) == sha:
        return
    for attempt in range(3):
        try:
            offset = tmp.stat().st_size if tmp.is_file() else 0
            if not size or offset >= size:
                offset = 0
            request = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
            with urlopen(request, timeout=90) as source:
                if not source.geturl().startswith("https://"):
                    raise ValueError("Transferência insegura.")
                if source.status == 200:
                    offset = 0
                elif source.status != 206 or not source.getheader("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Intervalo de download inválido.")
                with tmp.open("ab" if offset else "wb") as output:
                    last = 0
                    while chunk := source.read(2**20):
                        offset += len(chunk)
                        if offset > (size or 128 * 2**20):
                            raise ValueError("Arquivo maior que o esperado.")
                        output.write(chunk)
                        if progress and time.monotonic() - last > .3:
                            last = time.monotonic()
                            progress(offset)
            if size and offset != size:
                raise OSError("Transferência incompleta.")
            if digest(tmp) != sha:
                tmp.unlink()
                raise OSError("A assinatura do arquivo baixado não confere.")
            tmp.replace(path)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def install_models(root):
    catalog = json.loads((HERE / "catalog.json").read_text("utf8"))
    folder = root / catalog["id"]
    folder.mkdir(parents=True, exist_ok=True)
    if folder.resolve() != root.resolve() / catalog["id"]:
        raise ValueError("A pasta do FLiTo não pode ser um atalho.")
    total = sum(f["size"] for f in catalog["files"])
    done = 0
    (folder / "LICENSE_MODEL").unlink(missing_ok=True)
    shutil.copyfile(HERE / "LICENSE_MODEL", folder / "LICENSE_MODEL")
    for item in catalog["files"]:
        def tick(count):
            report(99 * (done + count) / total, "Verificando e instalando " + item["label"])
        tick(0)
        url = f"https://huggingface.co/{item['repo']}/resolve/{item['revision']}/{item['path']}"
        download(url, folder / item["filename"], item["sha256"], item["size"], tick)
        done += item["size"]
    report(100, "Pacote FLiTo verificado e pronto para uso.")


def install_runtime(folder):
    if sys.version_info[:2] != (3, 12) or sys.platform != "win32":
        raise ValueError("Este instalador usa o Python integrado 3.12 para Windows x64.")
    package = folder / "flexicubes"
    package.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as stage:
        for name, sha in FLEX_FILES.items():
            file = Path(stage) / name
            download(FLEX + name, file, sha)
            if name == "flexicubes.py":
                code = file.read_text("utf8").replace("from kaolin.utils.testing import check_tensor",
                    "# Wildllama: replaced the Kaolin shape check with a local equivalent.\nfrom . import check_tensor")
                file.write_text(code, encoding="utf8", newline="\n")
            file.replace(package / name)
        (package / "__init__.py").write_text(
            "def check_tensor(t, shape, throw=False):\n"
            "    return t.ndim == len(shape) and all(m is None or t.shape[i] == m for i, m in enumerate(shape))\n",
            encoding="utf8")
        wheel = Path(stage) / "fast.whl"
        download(SIMPLIFIER, wheel, SIMPLIFIER_SHA)
        with ZipFile(wheel) as archive:
            archive.extractall(folder)
    report(100, "Componentes 3D instalados.")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("runtime", "models"):
        raise SystemExit("install.py runtime|models DIRECTORY")
    try:
        (install_runtime if sys.argv[1] == "runtime" else install_models)(Path(sys.argv[2]))
    except Exception as exc:
        print(json.dumps({"error": f"Falha na instalação 3D: {str(exc)[:250]}"}), flush=True)
        sys.exit(1)
