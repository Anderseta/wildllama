"""Sparse surface extraction on CUDA. Units range from -1 to 1 in LiTo coordinates."""

import torch

from flexicubes.flexicubes import FlexiCubes


def pack(points, n):
    x, y, z = points.unbind(-1)
    return (x * n + y) * n + z


def unpack(ids, n):
    return torch.stack((ids // (n*n), ids // n % n, ids % n), -1)


class SparseSurface(FlexiCubes):
    def __init__(self, positions):
        super().__init__(device=positions.device)
        self.positions = positions

    def _get_case_id(self, occ_fx8, surf_cubes, res):
        # Only ambiguous surface cubes can invert each other. Look them up by
        # position, without allocating a 256³ x 5 int64 topology volume.
        cases = (occ_fx8[surf_cubes] * self.cube_corners_idx.to(self.device)).sum(-1)
        config = self.check_table.to(self.device)[cases]
        check = (config[:, 0] == 1).nonzero().flatten()
        if len(check):
            cells = self.positions[surf_cubes][check] + 1
            keys = pack(cells, res + 2)
            neighbors = pack(cells + config[check, 1:4], res + 2)
            indices = torch.searchsorted(keys, neighbors).clamp_max_(len(keys) - 1)
            invert = check[keys[indices] == neighbors]
            cases[invert] = config[invert, -1]
        return cases

    def _identify_surf_edges(self, scalar_field, cube_idx, surf_cubes):
        # Pack vertex pairs as sortable integers, keeping orientation.
        n = scalar_field.numel()
        pairs = cube_idx[surf_cubes][:, self.cube_edges].reshape(-1, 2).long()
        keys, index, counts = torch.unique(pairs[:, 0] * n + pairs[:, 1],
                                          return_inverse=True, return_counts=True)
        a, b = keys // n, keys % n
        cross = (scalar_field[a] < 0) != (scalar_field[b] < 0)
        edges = torch.stack((a[cross], b[cross]), 1)
        mapping = torch.full_like(keys, -1)
        mapping[cross] = torch.arange(len(edges), device=a.device)
        return edges, mapping[index], counts[index], cross[index]

    def _compute_reg_loss(self, vd, *args):
        # This regularizer is only useful during training.
        return vd.new_empty(0)


def extract(cells, features, res=256):
    # Sum neighboring predictions in a fixed order. Each pass touches a vertex
    # at most once, so repeated runs don't depend on atomic-add scheduling.
    device = cells.device
    axis = torch.arange(2, device=device)
    corners = torch.cartesian_prod(axis, axis, axis).flip(1)
    n = res + 1
    steps = pack(corners, n)
    indices = pack(cells, n)
    field = torch.zeros((n**3, 5), device=device)
    for j in range(8):
        row = indices + steps[j]
        field[row, 0] += features[:, j] - 1 / res
        field[row, 1:4] += features[:, 8 + j*3:11 + j*3]
        field[row, 4] += 1
    inside = (field[:, 0] < 0).view(n, n, n)
    any_inside = inside[:-1, :-1, :-1].clone()
    all_inside = any_inside.clone()
    for x, y, z in ((1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)):
        corner = inside[x:x+res, y:y+res, z:z+res]
        any_inside.logical_or_(corner)
        all_inside.logical_and_(corner)
    surface = (any_inside & ~all_inside).nonzero()
    if not len(surface):
        raise ValueError("Não foi possível extrair a superfície. Tente uma imagem com o objeto inteiro e em destaque.")
    del inside, any_inside, all_inside, corner
    grid = torch.zeros(res**3, dtype=torch.int32, device=device)
    grid[pack(cells, res)] = torch.arange(1, len(cells) + 1, dtype=torch.int32, device=device)
    rows = grid[pack(surface, res)]
    weights = features[rows - 1, 32:53].masked_fill_(rows[:, None] == 0, 0.)
    del grid
    ids, cube_idx = torch.unique(pack(surface, n)[:, None] + steps, return_inverse=True)
    attrs = field[ids]
    del field
    mean = attrs[:, :4] / attrs[:, 4:].clamp_min(1)
    sdf = torch.where(attrs[:, 4] > 0, mean[:, 0], 1.)
    vertices = (unpack(ids, n).float() + .5 * torch.tanh(mean[:, 1:4])) * (2 / res) - 1
    v, f, _, _ = SparseSurface(surface)(
        vertices, sdf, cube_idx, res, beta=weights[:, :12], alpha=weights[:, 12:20], gamma_f=weights[:, 20])
    return v.cpu().numpy(), f.cpu().numpy()
