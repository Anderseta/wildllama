"""Private, offline FLiTo worker. Called by Wildllama for one object at a time."""

import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
# The application starts Python in isolated mode. Only load our private code.
sys.path.insert(0, str(HERE))
MODEL_ID = "apple-FLiTo"


def report(percent, message, **fields):
    print(json.dumps(dict(percent=percent, message=message, **fields), ensure_ascii=True), flush=True)


def generate(folder, models, runtime):
    start = time.monotonic()
    settings = json.loads((folder / "request.json").read_text("utf8"))
    if settings.get("model") != MODEL_ID or settings["detail"] not in ("light", "balanced", "native", "custom"):
        raise ValueError("Modelo ou nível de detalhe incompatível.")
    seed, coverage = settings["seed"], settings["coverage"]
    if type(seed) is not int or not 0 <= seed < 2**32 or type(coverage) is not int or not 60 <= coverage <= 95:
        raise ValueError("Ajuste a seed e o enquadramento da imagem.")
    root = models / MODEL_ID
    for item in json.loads((HERE / "catalog.json").read_text("utf8"))["files"]:
        path = root / item["filename"]
        if item["role"] != "Recorte" and (not path.is_file() or path.stat().st_size != item["size"]):
            raise ValueError("O pacote FLiTo está incompleto. Use Verificar em Modelos → 3D.")
    report(4, "Conferindo a imagem")
    from prepare import read_image, frame, cutout
    from formats import normalize, paint, save_glb
    import numpy as np

    image = read_image(folder / "source")
    alpha = image.getchannel("A")
    transparent = alpha.getextrema()[0] < 240 and sum(alpha.histogram()[:240]) > alpha.width * alpha.height * .001
    automatic = settings["remove_background"] and not transparent
    if automatic and not (root / "birefnet-lite-1024.onnx").is_file():
        raise ValueError("Instale o BiRefNet em Modelos → 3D ou desative o recorte automático.")

    # For opaque photos, overlap the CPU matte with the CUDA/PyTorch startup.
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(1)
    matte = pool.submit(cutout, image, root) if automatic else None
    pool.shutdown(wait=False)
    report(6, "Separando o objeto e preparando o CUDA" if automatic else "Preparando o CUDA")
    sys.path.insert(1, str(runtime))
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("O FLiTo precisa de uma GPU NVIDIA com CUDA e suporte a BF16.")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    free, total = torch.cuda.mem_get_info()
    budget = min(free - 768 * 1024**2, settings["budget_mib"] * 1024**2)
    if budget < 2400 * 1024**2:
        raise ValueError("Não há VRAM livre suficiente para o FLiTo. Libere a GPU e tente novamente.")
    torch.cuda.set_per_process_memory_fraction(budget / total)
    if matte is not None:
        report(9, "Finalizando o recorte automático")
        image.putalpha(matte.result())
    report(13, "Centralizando o objeto" if not transparent else "Usando a transparência da imagem")
    crop = frame(image, coverage)
    del image
    crop.resize((256, 256)).save(folder / "preview.png", compress_level=3)
    timings = {"input": time.monotonic() - start}

    from flito import load_apple, image_tokens, flow, voxel_tokens, stage, occupancy
    from decoders import mesh_features, gaussians
    from geometry import extract

    def occupied(z, w, prefix):
        tokens = voxel_tokens(z, stage(w, prefix + "voxel_decoder."))
        cells = (occupancy(tokens, root) >= 0).nonzero()
        if not len(cells):
            raise ValueError("O modelo não encontrou volume. Use uma imagem mais nítida do objeto.")
        return cells

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        report(15, "Analisando a imagem com DINOv2")
        rgba = torch.as_tensor(np.array(crop), device="cuda").permute(2, 0, 1)[None].float() / 255
        ckpt = load_apple(root / "flito_4step_dmdinit.ckpt")
        cond = image_tokens(rgba, ckpt, root)
        torch.cuda.synchronize()
        t = time.monotonic()
        timings["vision"] = t - start - timings["input"]
        report(20, "Carregando o FLiTo 4-Step DMD")
        z = flow(cond, ckpt, seed, report)
        del cond
        torch.cuda.empty_cache()
        timings["flow"] = time.monotonic() - t
        t = time.monotonic()
        report(58, "Localizando a superfície com LiTo e TRELLIS")
        cells = occupied(z, load_apple(root / "lito_new_ft_voxel.ckpt"), "")
        report(62, "Calculando a geometria")
        cells, features = mesh_features(z, cells, ckpt, report)
        with torch.autocast("cuda", enabled=False):
            report(77, "Construindo vértices e triângulos")
            # Pin the order of FlexiCubes' weighted reductions. A tiny change
            # in rounding can otherwise change the ordering of edge collapses.
            torch.use_deterministic_algorithms(True)
            try:
                v, f = extract(cells, features)
            finally:
                torch.use_deterministic_algorithms(False)
        del cells, features
        torch.cuda.empty_cache()
        timings["mesh"] = time.monotonic() - t
        gs = None
        t = time.monotonic()
        if settings["color"]:
            report(82, "Estimando as cores da superfície")
            gs = gaussians(z, occupied(z, ckpt, "pretrained_tokenizer."), ckpt)
        del z, ckpt, rgba
        timings["appearance"] = time.monotonic() - t
    peak = torch.cuda.max_memory_allocated() // (1024**2)
    reserved = torch.cuda.max_memory_reserved() // (1024**2)
    torch.cuda.empty_cache()
    t = time.monotonic()
    native = len(f)
    report(88, "Preparando a malha" if settings["detail"] == "native" else "Simplificando a malha")
    v, f = normalize(v, f, settings["detail"], settings.get("target", 0))
    rgb = None
    if gs is not None:
        report(92, "Aplicando as cores nos vértices")
        rgb = paint(v, gs)
        del gs
    report(97, "Salvando o objeto em GLB")
    save_glb(folder / "model.glb", v, f, rgb)
    timings["output"] = time.monotonic() - t
    result = dict(model=MODEL_ID, seed=seed, detail=settings["detail"], color=bool(settings["color"]),
                  coverage=coverage, remove_background=bool(settings["remove_background"]),
                  background="alpha" if transparent else "removed" if automatic else "original",
                  steps=4, target=settings.get("target", 0), vertices=len(v), triangles=len(f), native_triangles=native,
                  size=(folder / "model.glb").stat().st_size, elapsed_ms=round((time.monotonic() - start) * 1000),
                  allocated_mib=peak, reserved_mib=reserved, stages_ms={k: round(v*1000) for k, v in timings.items()})
    (folder / "result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    report(99, "Liberando a GPU")


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "generate":
        generate(*map(Path, sys.argv[2:]))
    elif len(sys.argv) == 5 and sys.argv[1] == "export":
        from formats import export
        export(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    else:
        raise ValueError("Comando inválido do gerador 3D.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        message = str(exc)
        if "out of memory" in message.lower():
            message = "A memória de trabalho da GPU acabou. Desative a cor ou libere VRAM e tente novamente."
        elif not isinstance(exc, ValueError):
            message = f"Falha no gerador 3D ({type(exc).__name__}): {message[:360]}"
        report(0, "", error=message)
        sys.exit(1)
