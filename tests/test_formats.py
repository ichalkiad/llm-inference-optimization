"""Fake quantization against llm-compressor's own quantize-dequantize, bit for bit, and Four Over Six."""

import pytest

torch = pytest.importorskip("torch")

from llmopt import checkpoint  # noqa: E402
from llmopt.fq import formats, four_six  # noqa: E402
from llmopt.fq.apply import dequantize_fp8, dequantize_nvfp4, unpack_fp4  # noqa: E402


def weights(n, k):
    """Weight-like BF16 tensors with the hard cases: outliers, an all-zero block, values that underflow."""
    torch.manual_seed(0)
    plain = torch.randn(n, k) * 0.02
    outliers, small = plain.clone(), plain.clone()
    outliers[3, 5], outliers[7] = 0.9, outliers[7] * 30
    small[0, :16], small[1, 16:32], small[2] = 0, 1e-9, 1e-6
    return [w.to(torch.bfloat16) for w in (plain, outliers, small)]


def reference_weight(w, preset):
    pytest.importorskip("llmcompressor")
    from compressed_tensors.quantization import fake_quantize, preset_name_to_scheme
    from llmcompressor.observers import Observer
    args = preset_name_to_scheme(preset, ["Linear"]).weights
    observer = Observer.load_from_registry("memoryless-minmax", base_name="weight", args=args)
    observer(w)
    q = observer.get_qparams()
    return fake_quantize(w, q["scale"], q["zero_point"], args, global_scale=q["global_scale"])


def reference_activation(x, preset, global_scale=None):
    pytest.importorskip("llmcompressor")
    from compressed_tensors.quantization import fake_quantize, preset_name_to_scheme
    from compressed_tensors.quantization.utils import compute_dynamic_scales_and_zp
    args = preset_name_to_scheme(preset, ["Linear"]).input_activations
    scale, zero = compute_dynamic_scales_and_zp(x, args, torch.nn.Module(), global_scale=global_scale)
    return fake_quantize(x, scale, zero, args, global_scale=global_scale)


@pytest.mark.parametrize("case", range(3))
def test_weights_equal_llm_compressor(case):
    w = weights(256, 512)[case]
    assert torch.equal(formats.nvfp4_qdq(w, formats.nvfp4_weight_global_scale([w])), reference_weight(w, "NVFP4"))
    assert torch.equal(formats.fp8_channel_qdq(w), reference_weight(w, "FP8_DYNAMIC"))
    assert torch.equal(formats.fp8_block_qdq(w), reference_weight(w, "FP8_BLOCK"))
    partial = weights(200, 320)[case]                 # blocks at the edge are smaller than 128 x 128
    assert torch.equal(formats.fp8_block_qdq(partial), reference_weight(partial, "FP8_BLOCK"))


def test_activations_equal_llm_compressor():
    torch.manual_seed(0)
    x = (torch.randn(2, 37, 512) * torch.linspace(0.1, 8, 512)).to(torch.bfloat16)
    scale = formats.nvfp4_global_scale((x.abs().max() * 1.1).to(torch.bfloat16))
    assert torch.equal(formats.nvfp4_qdq(x, scale), reference_activation(x, "NVFP4", scale))
    assert torch.equal(formats.fp8_token_qdq(x), reference_activation(x, "FP8_DYNAMIC"))
    assert torch.equal(formats.fp8_group_qdq(x), reference_activation(x, "FP8_BLOCK"))


@pytest.mark.parametrize("values, scaled_to_four", [([10, 20, 30, 40], True), ([15, 30, 120, 180], False)])
def test_four_over_six_picks_the_better_scale(values, scaled_to_four):
    block = torch.tensor(values + [0] * 12, dtype=torch.float32).reshape(1, 16)       # the paper's examples
    assert bool(four_six.quantize(block, torch.ones(1))[2].item()) is scaled_to_four


def test_four_over_six_never_loses_to_six():
    w = weights(256, 512)[0]
    scale = four_six.group_global_scale([w])

    def block_errors(rule):
        q, s, _ = four_six.quantize(w, scale, rule=rule)
        difference = four_six.dequantize(q, s, scale, torch.float32) - w.float()
        return difference.unflatten(-1, (-1, 16)).square().sum(-1)
    assert (block_errors("mse") <= block_errors("static_6") + 1e-12).all()


@pytest.mark.parametrize("scheme", ["nvfp4", "fp8_block", "fp8_channel"])
def test_stored_tensors_decode_to_the_quantized_weights(scheme):
    w = weights(256, 512)[1]
    stored, = checkpoint.unit_tensors(scheme, [w], amax=3.0)
    if scheme == "nvfp4":
        q, s, _ = four_six.quantize(w, stored["weight_global_scale"])
        assert torch.equal(unpack_fp4(stored["weight_packed"], *w.shape), q.float())
        decoded = dequantize_nvfp4(stored["weight_packed"], stored["weight_scale"], stored["weight_global_scale"],
                                   *w.shape)
        assert torch.equal(decoded, four_six.dequantize(q, s, stored["weight_global_scale"]))
    else:
        expected = formats.fp8_block_qdq(w) if scheme == "fp8_block" else formats.fp8_channel_qdq(w)
        assert torch.equal(dequantize_fp8(stored["weight"], stored["weight_scale"]), expected)
