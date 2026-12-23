"""Build the optional, dense MiniMax FlashAttention-4 SM120 forward kernel.

The DSL, Torch and QuACK are build-time dependencies only. The native runner
loads the cubin with the CUDA driver and uses its existing stream and tensors.
"""
import argparse
from functools import lru_cache
from importlib import metadata
import os
from pathlib import Path
import re
import sys
import tempfile
import types


@lru_cache(maxsize=1)
def import_forward():
    # The top-level packages also register Torch operators and the POSIX-only
    # fcntl JIT cache. Import only the offline compiler's package submodules.
    for module, distribution in (("flash_attn.cute", "flash-attn-4"), ("quack", "quack-kernels")):
        package = types.ModuleType(module)
        root = metadata.distribution(distribution).locate_file(module.replace(".", "/"))
        package.__path__ = [str(root)]
        package.__file__ = str(root / "__init__.py")
        package.__package__ = module
        package.__version__ = metadata.version(distribution)
        sys.modules[module] = package
    import quack.dsl  # noqa: F401 - registers CuTe tensor indexing
    from flash_attn.cute.flash_fwd_sm120 import FlashAttentionForwardSm120
    return FlashAttentionForwardSm120


def tma_forward(parent):
    """H3 full attention on SM120. Keep the FA4 Q loader, MMA and epilogue."""
    import cutlass
    import cutlass.cute as cute
    from quack import layout_utils
    from cutlass.cute.nvgpu import cpasync
    from flash_attn.cute import ampere_helpers as sm80_utils
    from cutlass import const_expr
    from flash_attn.cute.utils import AuxData
    from cutlass._mlir.dialects import cute as ircute, cute_nvgpu, llvm
    from cutlass.cutlass_dsl import dsl_user_op

    # An SM120 128-byte swizzle spans half a D128 row. Issue both planes
    # against a single transaction barrier, preserving FA4's shared layout.
    @dsl_user_op
    def copy_pair(atom, a, b, bar, row, h, *, loc=None, ip=None):
        t = ircute.PtrType.get(cutlass.Int8.mlir_type, cutlass.AddressSpace.generic, 64)
        addr = cute_nvgpu.get_tma_desc_addr(t, atom._unpack(tma_bar_ptr=bar), loc=loc, ip=ip)
        desc = addr.toint().ir_value()
        llvm.inline_asm(
            None,
            [
                a.toint().ir_value(),
                b.toint().ir_value(),
                desc,
                bar.toint().ir_value(),
                row.ir_value(),
                h.ir_value(),
            ],
            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$2, {0, $4, $5}], [$3];\n"
            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [$1], [$2, {64, $4, $5}], [$3];",
            "r,r,l,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    class FlashBulk(parent):
        @cute.jit
        def __call__(self, mQ, mK, mV, mO, mLSE, softmax_scale, stream=None):
            shape = (self.tile_n, 128)
            layout = cute.tile_to_shape(self._get_smem_layout_atom()[1], shape, (0, 1))

            def make_map(t):
                tensor = cute.make_tensor(t.iterator, cute.select(t.layout, mode=[1, 3, 2]))
                return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), tensor, layout, shape)

            ak, _ = make_map(mK)
            av, _ = make_map(mV)
            parent.__call__(
                self, mQ, mK, mV, mO, mLSE, softmax_scale, aux_data=AuxData((ak, av)), stream=stream
            )

        @cute.jit
        def transfer(self, atom, buf, bar, row, tid, head_idx):
            if tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(bar, self.tile_n * 256)
                copy_pair(atom, buf, buf + self.tile_n * 64, bar, row * self.tile_n, head_idx)

        @cute.jit
        def load_K(
            self, gmem_tiled_copy, tKgK, tKsK, tKcK, t0KcK, tKpK, block,
            smem_pipe_write, seqlen, need_predicates: cutlass.Constexpr,
        ):
            # The first K also uses TMA. Out-of-range rows are zero-filled
            # and their scores are still masked before the softmax.
            pass

        @cute.jit
        def compute_one_n_block(
            self,
            n_block,
            smem_pipe_read,
            smem_pipe_write,
            mma_params,
            smem_copy_params,
            softmax,
            load_K,
            load_V,
            score_mod,
            batch_idx,
            head_idx,
            m_block,
            seqlen,
            aux_data,
            mask_fn=None,
            is_first_n_block: cutlass.Constexpr = False,
            check_inf: cutlass.Constexpr = True,
            next_k_block=None,
            prefetch_min=0,
        ):
            ak, av = aux_data.tensors

            # The 64x64, single-stage Q_in_regs layout reuses Q for V.
            # Append two 8-byte transaction barriers beyond V and K.
            off = self.tile_m * 128
            base = cute.arch.get_dyn_smem(cutlass.Float16, alignment=1024)
            vb = cute.recast_ptr(base + off + self.tile_n * 128, dtype=cutlass.Int64)
            kb = vb + 1
            tid = cute.arch.thread_idx()[0]
            # FA4 walks columns backwards. K and V each start at phase zero.
            parity = (n_block ^ ((seqlen.seqlen_k - 1) // self.tile_n)) & 1
            if const_expr(is_first_n_block):
                cute.arch.cp_async_wait_group(0)
                if tid == 0:
                    cute.arch.mbarrier_init(vb, 1)
                    cute.arch.mbarrier_init(kb, 1)
                    cute.arch.fence_view_async_shared()
                self.transfer(ak, base + off, kb, n_block, tid, head_idx)
            cute.arch.barrier()
            # Complete all readers before reusing either plane. Overlap the
            # V load with QK, then the next K with online softmax and PV.
            self.transfer(av, base, vb, n_block, tid, head_idx)
            cute.arch.mbarrier_wait(kb, parity)
            acc = cute.make_rmem_tensor(
                mma_params.thr_mma_qk.partition_shape_C((self.tile_m, self.tile_n)), cutlass.Float32
            )
            acc.fill(0.0)
            sm80_utils.gemm(
                mma_params.thr_mma_qk,
                acc,
                mma_params.tSrQ,
                mma_params.tSrK,
                smem_copy_params.tSsQ,
                smem_copy_params.tSsK[None, None, None, 0],
                smem_copy_params.smem_thr_copy_Q,
                smem_copy_params.smem_thr_copy_K,
                A_in_regs=True,
            )
            if const_expr(is_first_n_block):
                mask_fn(acc, n_block=n_block)
            cute.arch.barrier()
            if n_block > 0:
                self.transfer(ak, base + off, kb, n_block - 1, tid, head_idx)
            h3_update(softmax, acc, mma_params.acc_O, is_first_n_block)
            prob = cute.make_fragment_like(acc, self.dtype)
            prob.store(acc.load().to(self.dtype))
            cute.arch.mbarrier_wait(vb, parity)
            sm80_utils.gemm_rs(
                mma_params.thr_mma_pv,
                mma_params.acc_O,
                layout_utils.reshape_acc_to_frgA(prob),
                mma_params.tOrVt,
                smem_copy_params.tOsVt[None, None, None, 0],
                smem_copy_params.smem_thr_copy_V,
            )

    # Match the original MiniMax attention's pairwise reduction. This
    # specialization never returns logsumexp and has no mask except tails.
    @cute.jit
    def h3_norm(self, final_scale: cutlass.Float32 = 1.0, sink_val=None):
        scales = cute.make_fragment_like(self.row_max, cutlass.Float32)
        for r in cutlass.range_constexpr(cute.size(self.row_sum)):
            total = self.row_sum[r]
            total = total + cute.arch.shuffle_sync_bfly(total, offset=2)
            total = total + cute.arch.shuffle_sync_bfly(total, offset=1)
            scales[r] = cute.arch.rcp_approx(total) * final_scale
        return scales

    from flash_attn.cute import utils as futils

    # Do not fuse this multiplication into the first add of the new tile.
    # One extra FMA here changes pixels after multiple diffusion steps.
    @dsl_user_op
    def rounded(x, y, *, loc=None, ip=None):
        return cutlass.Float32(
            llvm.inline_asm(
                cutlass.Float32.mlir_type,
                [x.ir_value(), y.ir_value()],
                "mul.rn.f32 $0, $1, $2;",
                "=f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )

    @cute.jit
    def h3_update(self, acc_S, acc_O, first: cutlass.Constexpr):
        scores = layout_utils.reshape_acc_to_mn(acc_S)
        target = layout_utils.reshape_acc_to_mn(acc_O)
        for r in cutlass.range_constexpr(cute.size(self.row_max)):
            vals = scores[r, None].load()
            top = futils.fmax_reduce(
                vals, init_val=None if const_expr(first) else self.row_max[r], arch=self.arch
            )
            top = cute.arch.warp_reduction_max(top, threads_in_group=4)
            subtotal = cutlass.Float32(0.0)
            if const_expr(not first):
                subtotal = self.row_sum[r]
                factor = cute.math.exp2((self.row_max[r] - top) * self.scale_log2, fastmath=True)
                subtotal = rounded(subtotal, factor)
                if factor != 1.0:
                    target[r, None].store(target[r, None].load() * factor)
            self.row_max[r] = top
            values = cute.math.exp2(vals * self.scale_log2 - top * self.scale_log2, fastmath=True)
            self.row_sum[r] = futils.fadd_reduce(values, init_val=subtotal, arch=self.arch)
            scores[r, None].store(values)

    return FlashBulk, h3_norm


def compile_forward(directory, m, n, registers, threads=128, stages=1, bulk=False):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_tensor
    from cuda.bindings import driver

    def tensor():
        # Logical BSHD view of already packed BHSD. Only S and stride(H)
        # are dynamic. There is a single batch and exactly 56 D128 heads.
        return make_fake_tensor(
            cutlass.Float16, (1, cute.sym_int32(), 56, 128),
            (0, 128, cute.sym_int32(divisibility=128), 1), assumed_align=16,
        )

    forward = import_forward()
    from flash_attn.cute.softmax import Softmax
    from quack import layout_utils

    @cute.jit
    def rescale_output(self, acc_O: cute.Tensor, row_scale: cute.Tensor) -> None:
        # Most K/V tiles do not change any running row maximum. Only skip
        # an entire warp of identity multiplies. Keep the original scales,
        # reduction order and final FP32 normalization, even for tails.
        tile = layout_utils.reshape_acc_to_mn(acc_O)
        assert cute.size(row_scale) == cute.size(tile, mode=[0])
        changed = row_scale[0] != 1.0
        for r in cutlass.range_constexpr(1, cute.size(row_scale)):
            changed = changed | (row_scale[r] != 1.0)
        if cute.arch.vote_any_sync(changed):
            for r in cutlass.range_constexpr(cute.size(row_scale)):
                tile[r, None].store(tile[r, None].load() * row_scale[r])

    if bulk:
        if (m, n, registers, threads, stages) != (64, 64, True, 128, 1):
            raise ValueError("Unsupported H3 TMA layout")
        forward, finalize = tma_forward(forward)

    if not forward.can_implement(cutlass.Float16, 128, 128, m, n, stages, threads, False, registers):
        raise ValueError("Unsupported FA4 tile")
    op = forward(cutlass.Float16, 128, 128, 1, is_causal=False, pack_gqa=False,
                 tile_m=m, tile_n=n, num_stages=stages, num_threads=threads, Q_in_regs=registers)
    cwd = Path.cwd()
    original, original_finalize = Softmax.rescale_O, Softmax.finalize
    try:
        if bulk:
            Softmax.finalize = finalize
        Softmax.rescale_O = rescale_output
        os.chdir(directory)
        cute.compile(op, tensor(), tensor(), tensor(), tensor(), None, cutlass.Float32(1.0),
                     stream=driver.CUstream(0), options=f'--keep-cubin --keep-ptx --dump-dir="{directory.as_posix()}"')
    finally:
        Softmax.rescale_O, Softmax.finalize = original, original_finalize
        os.chdir(cwd)
    ptx, = directory.glob("*.ptx")
    code = ptx.read_text(encoding="utf-8")
    symbol, = re.findall(r"\.visible\s+\.entry\s+(\w+)\(", code)
    # A driver launch must never rely on a guessed DSL parameter layout.
    params = re.findall(r"^\s*\.param\s+([^\n]+)", code, re.M)
    signature = [re.sub(r"\w+_param_\d+", "arg", p.rstrip(",")) for p in params]
    # The K view carries sequence length for masking and phase parity.
    expected = [".align 8 .b8 arg[16]"] * (3 if bulk else 4) + [".f32 arg"]
    if bulk:
        expected += [".align 64 .b8 arg[128]"] * 2
        if "cp.async.bulk.tensor.3d" not in code or "mbarrier.try_wait" not in code:
            raise RuntimeError("Missing H3 TMA pipeline")
    if (signature != expected
            or not re.search(rf"\.reqntid\s+{threads},\s*1,\s*1", code)
            or ".target sm_120a" not in code
            or "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" not in code):
        raise RuntimeError(f"Unexpected kernel ABI: {signature}")
    shared = (max(m, n * stages) if registers else m + n * stages) + n * stages
    return symbol, ptx.with_suffix(".cubin").read_bytes(), shared * 128 * 2 + (16 if bulk else 0)


def emit(output, variants):
    os.environ["CUTE_DSL_ARCH"] = "sm_120a"
    os.environ["CUTE_DSL_ENABLE_TVM_FFI"] = "0"
    for name, version in (("flash-attn-4", "4.0.0b44"), ("quack-kernels", "0.6.5"),
                          ("nvidia-cutlass-dsl", "4.9.0")):
        if metadata.version(name) != version:
            raise ValueError(f"Install {name}=={version} to build this ABI")
    text = "// Generated by build-minimax-fa4.py. Do not edit.\n"
    for idx, (m, n, regs, threads, stages, bulk) in enumerate(variants):
        with tempfile.TemporaryDirectory(dir=output.parent) as work:
            name, cubin, shared = compile_forward(Path(work), m, n, regs, threads, stages, bulk)
        print(m, n, regs, threads, stages, len(cubin), shared, flush=True)
        text += f"alignas(16) static constexpr unsigned char cubin{idx}[] = {{\n"
        text += "".join(",".join(map(str, cubin[i:i+32])) + ",\n" for i in range(0, len(cubin), 32))
        text += "};\n"
        text += f'static constexpr FaKernel fa{idx}{{cubin{idx}, "{name}", {m}, {threads}, {shared}, {n if bulk else 0}}};\n'
    text += "static constexpr FaKernel variants[] = {" + ",".join(f"fa{i}" for i in range(len(variants))) + "};\n"
    if not output.exists() or output.read_text(encoding="utf-8") != text:
        output.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    # Narrow tiles for short sequences, larger tiles for full-size clips.
    # The third variant uses tensor maps for large K/V spans. All three
    # accumulate both products in FP32.
    emit(parser.parse_args().output.resolve(), [
        (64, 80, True, 128, 1, False),
        (128, 96, True, 256, 1, False),
        (64, 64, True, 128, 1, True),
    ])
