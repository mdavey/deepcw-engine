# C Port Notes

This document records the details used by the C implementation. It is intended for
future maintenance and for regenerating the port if the model is exported again.

## ONNX protobuf fields used

The C reader only understands the subset needed by these models. Unknown fields are
skipped by protobuf wire type.

| Message | Field | Number | Meaning |
|---|---|---|---|
| `ModelProto` | `graph` | 7 | `GraphProto` |
| `GraphProto` | `node` | 1 | `NodeProto` |
| `GraphProto` | `initializer` | 5 | `TensorProto` |
| `NodeProto` | `input` | 1 | repeated string |
| `NodeProto` | `output` | 2 | repeated string |
| `NodeProto` | `name` | 3 | string |
| `NodeProto` | `op_type` | 4 | string |
| `NodeProto` | `attribute` | 5 | `AttributeProto` |
| `TensorProto` | `dims` | 1 | repeated int64, packed or unpacked |
| `TensorProto` | `data_type` | 2 | varint |
| `TensorProto` | `float_data` | 4 | packed float32 |
| `TensorProto` | `int32_data` | 5 | packed int32 |
| `TensorProto` | `int64_data` | 7 | packed int64 |
| `TensorProto` | `name` | 8 | string |
| `TensorProto` | `raw_data` | 9 | bytes |
| `TensorProto` | `external_data` | 13 | rejected |
| `TensorProto` | `data_location` | 14 | rejected if nonzero |
| `AttributeProto` | `name` | 1 | string |
| `AttributeProto` | `f` | 2 | fixed32 |
| `AttributeProto` | `i` | 3 | varint |
| `AttributeProto` | `s` | 4 | string |
| `AttributeProto` | `floats` | 7 | packed fixed32 |
| `AttributeProto` | `ints` | 8 | packed varint |

Supported tensor element types: float32, uint8, int8, int32, int64.

## Weight binding

Most weights have semantic names (`encoder.N.conv_module.depthwise.weight`, etc.).
The FFN linears, attention input projection, input projection, and classifier weight
are exported as anonymous `val_N` initializers. They are bound through their named
biases:

1. Find the `Add` node that consumes the named bias.
2. Take the other input of that `Add`.
3. Find the `MatMul` node that produces it.
4. The MatMul's second input is the weight initializer.

The attention head count comes from the only integer-scalar `Mul` in the graph whose
value is greater than 2 and divides the hidden size. Frontend GroupNorm group counts
come from the `[0, groups, -1]` reshape constant after each frontend convolution.

## Architecture

| | `model.onnx` | `model_narrow.onnx` |
|---|---|---|
| Frontend | 1→32→64→96, k=3, stride (2,2) then (1,2) | 1→12→24 |
| GroupNorm groups | 8, 8, 8 | 6, 8 |
| Hidden `C` | 192 | 64 |
| Flattened frontend | 864 (96×9) | 24 (24×1) |
| Blocks | 6 | 3 |
| Heads / head dim | 6 / 32 | 4 / 16 |
| FFN hidden | 384 | 128 |
| Depthwise kernel | 17 | 15 |
| Frequency bins | 65 | 3 |

### Frontend

```text
for each stage:
    xq = dequantize(quantize_u8(x, input_scale, input_zero_point))
    y  = conv2d(xq, dequantized_weight, stride, pad=1)   # no bias
    y  = groupnorm(y, groups, affine_w, affine_b, eps=1e-5)
    y  = relu(y)

x = permute(y, [0, 2, 1, 3]) -> [T, C, F]
x = reshape(x, [T, C*F])
```

- QuantizeLinear uses round-half-to-even and clamps to `[0, 255]`.
- Frontend weights are int8 with per-output-channel scale and zero point.
- Flatten order is `[T, C, F]`, C-major. The narrow model's `F=1` hides an
  incorrect `[T, F, C]` ordering.

### Encoder

```text
h = x @ input_projection.weight + bias
h = layernorm(h, input_norm, eps=1e-6)
h += sinusoidal_positional_encoding

for each block:
    x = LN(x); x = x + 0.5 * FFN(x)
    x = LN(x); x = x + Attention(x)
    x = LN(x); x = x + ConvModule(x)
    x = LN(x); x = x + 0.5 * FFN(x)
    x = LN(x)

h = layernorm(h, output_norm, eps=1e-6)
logits = h @ classifier.weight + classifier.bias
```

Positional encoding:

```text
posenc[t, 2i]   = sin(t * 10000^(-2i/C))
posenc[t, 2i+1] = cos(t * 10000^(-2i/C))
```

Attention:

- `in_proj` is `x @ W_in + b_in`, with weight shape `[C, 3C]`.
- Q and K are each scaled by `head_dim^-0.25`; the product is `head_dim^-0.5`.
- Softmax is over time (the last axis).
- `out_proj` is `x @ W_out^T + b_out`.

Conv module:

- pointwise in `C -> 2C`
- GLU: `first * sigmoid(second)`
- depthwise 1D conv with zero padding `kernel/2`
- SiLU
- pointwise out `C -> C`

## Numeric parity

The C forward pass was compared against ONNX Runtime on fixed random spectrograms:

| Model | Max absolute log-prob error |
|---|---|
| `model.onnx` | ~1.1e-4 |
| `model_narrow.onnx` | ~8.6e-5 |

The frontend activations are quantized; small GroupNorm accumulation differences
can flip an occasional uint8 activation boundary. The resulting log-prob differences
are small and do not change the committed transcript in the test suite.

## Posterior stitcher row ownership

The stitcher keeps two rolling arrays indexed by absolute frame minus `row_base`:
a `[rows][classes]` log-probability sum and a per-row weight. `take()` commits text
and releases frames once they are behind `frozen_end`, then drops the released rows
and advances `row_base`.

When dropping rows, the live rows are moved to the front **and the vacated tail is
cleared**. The next `add_window()` accumulates into rows computed from
`frame - row_base`; if the tail still held old values, new window scores would be
added onto scores for rows that were already committed. That produced plausible
short decodes but dropped characters after the first committed text. The regression
coverage is the long `tests/fixtures/message_*.wav` set, which crosses several
12-second windows.

## Debug hook

Set `DEEPCW_DUMP_BLOCKS` to an existing directory to dump each encoder block output
(`block_00.bin`, ...) and the final logits (`logits.bin`) as raw little-endian float32.
This is a development aid only and is inactive unless the variable is set.

## Known limitations

- Batch size is fixed at 1 (mono audio). This matches the reference examples.
- WAV input must be integer PCM at 8, 16, or 32 bits per sample. 24-bit PCM and
  IEEE-float WAVs must be converted first (for example with `ffmpeg`).
- The loader expects the initializer naming used by the included exports. A future
  export that renames the semantic weights or changes the architecture will fail with
  a clear error rather than silently producing wrong output.
- Tensor `raw_data` is read as little-endian; this is correct for the supported
  x86-64/ARM Linux targets. Big-endian hosts are not currently handled.
- The frontend GroupNorm, QDQ, and anonymous-weight binding are specific to this model
  family. A genuinely different ONNX graph would need code changes.
- The streaming API requires a constant source rate and channel count for a stream.
- `deepcw_decode_wav` streams chunks, but the decoder still keeps a bounded audio
  history for posterior stitching (roughly 12 s plus context).
