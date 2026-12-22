"""GLB is the single source of truth. OBJ and PLY are created only on export."""

import json
from pathlib import Path
import struct

import numpy as np


def normals(vertices, triangles):
    v = vertices
    a, b, c = triangles.T
    n = np.cross(v[b] - v[a], v[c] - v[a])
    total = np.zeros_like(vertices, dtype=np.float64)
    for ids in (a, b, c):
        for j in range(3):
            total[:, j] += np.bincount(ids, n[:, j], minlength=len(vertices))
    length = np.linalg.norm(total, axis=1)
    total[length < 1e-22] = [0, 1, 0]
    return (total / np.where(length < 1e-22, 1, length)[:, None]).astype("<f4")


def paint(vertices, gaussians):
    from scipy.spatial import cKDTree

    points, opacity, colors = gaussians
    tree = cKDTree(points)
    rgb = np.empty_like(vertices)
    for offset in range(0, len(vertices), 65536):
        chunk = vertices[offset:offset + 65536]
        d, nearest = tree.query(chunk, k=min(8, len(points)), workers=4)
        weights = opacity[nearest] / (d + .001)
        color = np.einsum("ij,ijk->ik", weights, colors[nearest])
        rgb[offset:offset + len(chunk)] = color / np.maximum(weights.sum(1, keepdims=True), 1e-8)
    return rgb.clip(0, 1)


def normalize(vertices, faces, detail, target_count=0):
    if (not len(vertices) or not len(faces) or not np.isfinite(vertices).all()
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("A superfície retornou dados inválidos. Tente outra imagem ou seed.")
    if detail == "custom" and (type(target_count) is not int or target_count < 100 or target_count > 10000000):
        raise ValueError("Escolha de 100 a 10.000.000 de triângulos.")
    target = {"light": 60000, "balanced": 200000, "native": None, "custom": target_count}[detail]
    if target and target < len(faces):
        import fast_simplification
        vertices, faces = fast_simplification.simplify(
            np.array(vertices, dtype=np.float64, order="C"),
            np.array(faces, dtype=np.int32, order="C"), target_count=target)
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("A simplificação falhou. Use o nível de detalhe original.")
    return np.ascontiguousarray(vertices, dtype="<f4"), np.ascontiguousarray(faces, dtype="<u4")


def save_glb(path, xyz, faces, rgb):
    # Convert the z-up LiTo frame to right-handed glTF (y up).
    vertices = np.ascontiguousarray(xyz[:, [0, 2, 1]], dtype="<f4")
    vertices[:, 2] *= -1
    buffers, views, accessors = [], [], []
    size = 0

    def add(a, index=False):
        nonlocal size
        view = len(views)
        a = np.ascontiguousarray(a, dtype="<u4" if index else "<f4")
        buffers.append(a)
        views.append(dict(buffer=0, byteOffset=size, byteLength=a.nbytes, target=34963 if index else 34962))
        size += a.nbytes
        info = dict(bufferView=view, componentType=5125 if index else 5126,
                    count=len(a), type="SCALAR" if index else "VEC3")
        if view == 0:
            info.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        accessors.append(info)
        return view

    attrs = dict(POSITION=add(vertices), NORMAL=add(normals(vertices, faces)))
    if rgb is not None:
        attrs["COLOR_0"] = add(np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4))
    primitive = dict(attributes=attrs, indices=add(faces.ravel(), True), material=0, mode=4)
    material = dict(doubleSided=True, pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=.8))
    doc = dict(asset=dict(version="2.0", generator="Wildllama · Apple FLiTo 4-Step DMD"),
               buffers=[dict(byteLength=size)], bufferViews=views, accessors=accessors,
               scenes=[dict(nodes=[0])], scene=0, nodes=[dict(mesh=0)], materials=[material],
               meshes=[dict(name="FLiTo", primitives=[primitive])])
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    with path.open("xb") as f:
        f.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + size, len(header), b"JSON"))
        f.write(header)
        f.write(struct.pack("<I4s", size, b"BIN\0"))
        for buf in buffers:
            buf.tofile(f)


def read_mesh(path):
    """Read only the internal GLB layout. No paths or URIs from the file are followed."""
    with path.open("rb") as f:
        magic, version, size, length, tag = struct.unpack("<4sIII4s", f.read(20))
        if (magic != b"glTF" or version != 2 or size != path.stat().st_size
                or tag != b"JSON" or length > 32768):
            raise ValueError("Arquivo 3D inválido.")
        doc = json.loads(f.read(length))
        n, tag = struct.unpack("<I4s", f.read(8))
        if tag != b"BIN\0" or n + 28 + length != size:
            raise ValueError("Dados 3D incompletos.")
        start = f.tell()
        geo = doc["meshes"][0]["primitives"][0]

        def read(i, is_index=False):
            accessor = doc["accessors"][i]
            view = doc["bufferViews"][accessor["bufferView"]]
            count = accessor["count"] * (1 if is_index else 3)
            offset = view["byteOffset"]
            if (not 0 < count <= 64000000 or view["byteLength"] != count*4
                    or not 0 <= offset <= n - count*4):
                raise ValueError("Malha fora do formato esperado.")
            f.seek(start + offset)
            return np.fromfile(f, "<u4" if is_index else "<f4", count).reshape(-1, 3)

        attrs = geo["attributes"]
        xyz, normal, faces = read(attrs["POSITION"]), read(attrs["NORMAL"]), read(geo["indices"], True)
        rgb = None
        if "COLOR_0" in attrs:
            c = read(attrs["COLOR_0"]).clip(0, 1)
            rgb = np.where(c <= .0031308, 12.92*c, 1.055*c**(1/2.4) - .055)
        if len(normal) != len(xyz) or faces.max() >= len(xyz) or (rgb is not None and len(rgb) != len(xyz)):
            raise ValueError("Vértices ou faces inconsistentes.")
        return xyz, normal, faces, rgb


def export(source: Path, target: Path, fmt: str):
    xyz, normal, faces, rgb = read_mesh(source)
    if fmt == "obj":
        with target.open("x", encoding="ascii", newline="\n") as out:
            v = xyz if rgb is None else np.column_stack((xyz, rgb))
            np.savetxt(out, v, fmt="v " + " ".join(["%.9g"] * v.shape[1]))
            np.savetxt(out, normal, fmt="vn %.9g %.9g %.9g")
            np.savetxt(out, (faces+1).repeat(2, axis=1), fmt="f %d//%d %d//%d %d//%d")
    elif fmt == "ply":
        with target.open("xb") as out:
            axes = ("x", "y", "z", "nx", "ny", "nz")
            props = "".join(f"property float {key}\n" for key in axes)
            dtype = [("geometry", "<f4", (6,))]
            if rgb is not None:
                props += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                dtype.append(("rgb", "u1", (3,)))
            out.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n{props}"
                       f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
            v = np.empty(len(xyz), dtype=dtype)
            v["geometry"][:, :3], v["geometry"][:, 3:] = xyz, normal
            if rgb is not None:
                v["rgb"] = (rgb * 255).round()
            v.tofile(out)
            triangles = np.empty(len(faces), dtype=[("count", "u1"), ("idx", "<i4", (3,))])
            triangles["count"], triangles["idx"] = 3, faces
            triangles.tofile(out)
    else:
        raise ValueError("Formato de exportação desconhecido.")
