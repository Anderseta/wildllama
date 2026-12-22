"""Targeted CPU checks. No weight or GPU download."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from decoders import neighbors, sparse_conv, windows
from flito import sdpa
from formats import export, normalize, read_mesh, save_glb
from prepare import frame, read_image


class MeshTests(unittest.TestCase):
    def test_window_grouping(self):
        torch.manual_seed(31)
        cells = torch.cartesian_prod(*[torch.arange(10) for _ in range(3)])[::3]
        q, k, v = torch.randn(3, 1, len(cells), 12)
        for shift in (0, 4):
            group = (cells + shift) // 8
            mask = (group[:, None] == group[None]).all(-1)
            expected = sdpa(q, k, v, 3, mask)
            actual = windows(cells, shift)(q, k, v, 3)
            torch.testing.assert_close(actual, expected)

    def test_block_convolutions(self):
        torch.manual_seed(3)
        cells = torch.cartesian_prod(*[torch.arange(2) for _ in range(3)])
        cells = torch.cat((cells, cells + 2, cells + torch.tensor([0, 2, 0])))
        index = neighbors(cells, 4)
        w, b = torch.randn(5, 3, 3, 3, 4), torch.randn(5)
        for parent in (True, False):
            x = torch.randn(3 if parent else 24, 4)
            actual = sparse_conv(x, index, {"v.weight": w, "v.bias": b}, "v", parent)
            dense = torch.zeros(4, 4, 4, 4)
            dense[tuple(cells.T)] = x.repeat_interleave(8 if parent else 1, 0)
            y = torch.nn.functional.conv3d(dense.movedim(-1, 0)[None], w.movedim(-1, 1), b, padding=1)
            torch.testing.assert_close(actual, y[0].movedim(0, -1)[tuple(cells.T)])

    def test_sparse_surface(self):
        if len(sys.argv) < 2 and not (Path(__file__).parent / "flexicubes").is_dir():
            try:
                import flexicubes # noqa: F401
            except ImportError:
                self.skipTest("specify the installed runtime/mesh directory")
        from geometry import extract
        from flexicubes.flexicubes import FlexiCubes
        n = 6
        axis = torch.arange(n)
        cells = torch.cartesian_prod(axis, axis, axis)
        v = torch.arange(n+1)
        verts = torch.cartesian_prod(v,v,v).float()
        sdf = torch.linalg.vector_norm(verts - n/2,dim=1) - 1.8
        c = torch.arange(2)
        corners = torch.cartesian_prod(c,c,c).flip(1)
        ids = torch.arange((n+1)**3).view(n+1,n+1,n+1)[tuple((cells[:,None]+corners).movedim(-1,0))]
        weights = torch.zeros(len(cells), 53)
        weights[:, :8] = sdf[ids] + 1/n
        a,b,_,_ = FlexiCubes(device="cpu")(verts*2/n-1, sdf, ids, n, beta=weights[:,32:44],
              alpha=weights[:,44:52], gamma_f=weights[:,52])
        x,y = extract(cells,weights,n)
        np.testing.assert_allclose(x,a.numpy(),atol=1e-6)
        np.testing.assert_array_equal(y,b.numpy())

    def test_alpha_and_formats(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            path = folder / "source"
            image = Image.new("RGBA", (100, 200))
            image.paste((240,30,20,255), (40,0,60,120))
            image.save(path,format="PNG")
            crop = frame(read_image(path), 80)
            left,top,right,bottom = crop.getbbox()
            self.assertLess(abs(left+right-518),6)
            self.assertLess(abs(top+bottom-518),6)
            xyz = np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32)
            faces = np.array([[0,1,2]],np.uint32)
            a,b = normalize(xyz,faces,"custom",100)
            np.testing.assert_array_equal(a,xyz)
            np.testing.assert_array_equal(b,faces)
            for key in ("plain","color"):
                rgb = xyz*.5 if key=="color" else None
                file = folder/(key+".glb")
                save_glb(file,xyz,faces,rgb)
                p,n,f,c = read_mesh(file)
                np.testing.assert_array_equal(p, [[0,0,0],[1,0,0],[0,0,-1]])
                np.testing.assert_array_equal(n, [[0,1,0]]*3)
                np.testing.assert_array_equal(f, faces)
                if rgb is None:
                    self.assertIsNone(c)
                else:
                    np.testing.assert_allclose(c,rgb,atol=1e-6)
                for fmt in ("ply","obj"):
                    target = file.with_suffix("."+fmt)
                    export(file,target,fmt)
                    self.assertTrue(target.read_bytes().startswith(b"ply" if fmt=="ply" else b"v "))


if __name__ == "__main__":
    if len(sys.argv)>1:
        sys.path.insert(0,sys.argv.pop(1))
    torch.set_num_threads(2)
    unittest.main()
