"""Decode only supported still images. Avoid inference for transparent inputs."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_PIXELS = 40_000_000


def read_image(path: Path):
    try:
        with Image.open(path, formats=["JPEG", "PNG", "WEBP"]) as source:
            if source.width * source.height > MAX_PIXELS or min(source.size) < 16:
                raise ValueError("Use uma imagem de pelo menos 16 px por lado e até 40 megapixels.")
            if getattr(source, "is_animated", False):
                raise ValueError("Selecione uma imagem estática, sem animação.")
            if source.format == "JPEG":
                source.draft("RGB", (2048, 2048))
            image = ImageOps.exif_transpose(source).convert("RGBA")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("A imagem não pôde ser aberta. Envie um arquivo PNG, JPG ou WebP válido.") from exc
    image.thumbnail((3072, 3072), Image.Resampling.LANCZOS)
    if image.getchannel("A").getextrema()[1] < 10:
        raise ValueError("A imagem está totalmente transparente. Escolha outra imagem.")
    return image


def cutout(image, root):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 3
    session = ort.InferenceSession(str(root / "birefnet-lite-1024.onnx"), sess_options=opts,
                                   providers=["CPUExecutionProvider"])
    x = np.array(image.convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    x -= [.485, .456, .406]
    x /= [.229, .224, .225]
    mask = session.run(None, {session.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0]
    values = (255 / (1 + np.exp(-mask.clip(-30, 30)))).round().astype(np.uint8)
    if (values >= 100).sum() < 200:
        raise ValueError("O recorte automático não encontrou o objeto. Tente manter o fundo ou envie um PNG recortado.")
    return Image.fromarray(values).resize(image.size, Image.Resampling.BILINEAR)


def frame(image, margin):
    alpha = image.getchannel("A")
    box = alpha.point(lambda v: 255 if v > 24 else 0).getbbox()
    if not box:
        raise ValueError("O objeto ficou transparente. Tente outro fundo.")
    obj = image.crop(box)
    side = round(max(obj.size) * 100 / margin)
    canvas = Image.new("RGBA", (side, side))
    canvas.paste(obj, ((side - obj.width) // 2, (side - obj.height) // 2))
    return canvas.resize((518, 518), Image.Resampling.LANCZOS)
