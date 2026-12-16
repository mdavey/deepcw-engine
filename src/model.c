#include "model.h"
#include "util.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define DC_HAVE_X86_SIMD 1
#endif

static const DcOnnxTensor *need_init(const DcOnnxModel *m, const char *name,
                                     char *err, size_t err_len) {
    const DcOnnxTensor *t = dc_onnx_find_init(m, name);
    if (t == NULL) {
        dc_set_error(err, err_len, "model is missing initializer '%s'", name);
    }
    return t;
}


static const float *need_float_count(const DcOnnxModel *m, const char *name,
                                     size_t count, char *err, size_t err_len) {
    const DcOnnxTensor *t = need_init(m, name, err, err_len);
    if (t == NULL) {
        return NULL;
    }
    if (t->data_type != DC_ONNX_FLOAT || t->count != count) {
        dc_set_error(err, err_len, "initializer '%s' has wrong shape", name);
        return NULL;
    }
    return (const float *)t->data;
}

static const DcOnnxNode *find_consumer(const DcOnnxModel *m, const char *output,
                                       const char *op_type) {
    if (output == NULL) {
        return NULL;
    }
    for (int i = 0; i < m->n_nodes; i++) {
        const DcOnnxNode *n = &m->nodes[i];
        if (strcmp(n->op_type, op_type) != 0) {
            continue;
        }
        for (int j = 0; j < n->n_inputs; j++) {
            if (n->inputs[j] != NULL && strcmp(n->inputs[j], output) == 0) {
                return n;
            }
        }
    }
    return NULL;
}

static const DcOnnxTensor *weight_for_bias(const DcOnnxModel *m,
                                           const char *bias_name,
                                           char *err, size_t err_len) {
    const DcOnnxNode *add = NULL;
    for (int i = 0; i < m->n_nodes; i++) {
        const DcOnnxNode *n = &m->nodes[i];
        if (strcmp(n->op_type, "Add") != 0) {
            continue;
        }
        for (int j = 0; j < n->n_inputs; j++) {
            if (n->inputs[j] != NULL && strcmp(n->inputs[j], bias_name) == 0) {
                add = n;
                break;
            }
        }
        if (add != NULL) {
            break;
        }
    }
    if (add == NULL || add->n_inputs != 2) {
        dc_set_error(err, err_len, "cannot find bias add for '%s'", bias_name);
        return NULL;
    }
    const char *other = (strcmp(add->inputs[0], bias_name) == 0)
                            ? add->inputs[1]
                            : add->inputs[0];
    const DcOnnxNode *mm = NULL;
    for (int i = 0; i < m->n_nodes; i++) {
        const DcOnnxNode *n = &m->nodes[i];
        if (strcmp(n->op_type, "MatMul") == 0 && n->n_inputs == 2 &&
            strcmp(n->outputs[0], other) == 0) {
            mm = n;
            break;
        }
    }
    if (mm == NULL) {
        dc_set_error(err, err_len, "cannot find MatMul feeding '%s'", bias_name);
        return NULL;
    }
    return need_init(m, mm->inputs[1], err, err_len);
}

static const DcOnnxTensor *need_weight_for_bias(const DcOnnxModel *m,
                                                const char *bias_name,
                                                char *err, size_t err_len) {
    const DcOnnxTensor *t = weight_for_bias(m, bias_name, err, err_len);
    if (t == NULL) {
        return NULL;
    }
    if (t->data_type != DC_ONNX_FLOAT) {
        dc_set_error(err, err_len, "weight for '%s' is not float32", bias_name);
        return NULL;
    }
    return t;
}

static int load_frontend(DcModel *model, char *err, size_t err_len) {
    const DcOnnxModel *m = &model->onnx;
    int H = 1;
    int W = model->input_bins;
    int in_channels = 1;
    int n = 0;
    for (;;) {
        char wname[128];
        snprintf(wname, sizeof(wname), "frontend_qdq_%d_weight_int8", n);
        const DcOnnxTensor *wint = dc_onnx_find_init(m, wname);
        if (wint == NULL) {
            break;
        }
        if (n >= (int)(sizeof(model->frontend) / sizeof(model->frontend[0]))) {
            dc_set_error(err, err_len, "too many frontend stages");
            return -1;
        }
        if (wint->data_type != DC_ONNX_INT8 || wint->rank != 4) {
            dc_set_error(err, err_len, "frontend weight '%s' has wrong type/shape", wname);
            return -1;
        }
        DcFrontendStage *st = &model->frontend[n];
        memset(st, 0, sizeof(*st));
        st->out_channels = (int)wint->dims[0];
        st->in_channels = (int)wint->dims[1];
        st->kh = (int)wint->dims[2];
        st->kw = (int)wint->dims[3];
        if (st->in_channels != in_channels) {
            dc_set_error(err, err_len, "frontend channel chain is inconsistent at stage %d", n);
            return -1;
        }

        char dqname[128];
        snprintf(dqname, sizeof(dqname), "frontend_qdq_%d_weight_dq", n);
        const DcOnnxNode *dq = dc_onnx_find_node_output(m, dqname);
        if (dq == NULL || strcmp(dq->op_type, "DequantizeLinear") != 0) {
            dc_set_error(err, err_len, "cannot find dequantize node for stage %d", n);
            return -1;
        }
        const DcOnnxNode *conv = find_consumer(m, dqname, "Conv");
        if (conv == NULL) {
            dc_set_error(err, err_len, "cannot find conv node for stage %d", n);
            return -1;
        }
        int npads = 0;
        const int64_t *pads = dc_onnx_attr_ints(conv, "pads", &npads);
        if (npads == 4) {
            st->ph = (int)pads[0];
            st->pw = (int)pads[2];
            if (pads[1] != pads[0] || pads[3] != pads[2]) {
                dc_set_error(err, err_len, "asymmetric conv padding is unsupported");
                return -1;
            }
        }
        int nstrides = 0;
        const int64_t *strides = dc_onnx_attr_ints(conv, "strides", &nstrides);
        st->sh = 1;
        st->sw = 1;
        if (nstrides == 2) {
            st->sh = (int)strides[0];
            st->sw = (int)strides[1];
        }
        st->groups = (int)dc_onnx_attr_int(conv, "group", 1);
        if (st->groups != 1) {
            dc_set_error(err, err_len, "frontend conv groups are unsupported");
            return -1;
        }
        int nks = 0;
        const int64_t *ks = dc_onnx_attr_ints(conv, "kernel_shape", &nks);
        if (nks == 2 && (ks[0] != st->kh || ks[1] != st->kw)) {
            dc_set_error(err, err_len, "frontend kernel shape mismatch");
            return -1;
        }

        char sname[128];
        snprintf(sname, sizeof(sname), "frontend_qdq_%d_input_scale", n);
        const DcOnnxTensor *scale = need_init(m, sname, err, err_len);
        if (scale == NULL || scale->data_type != DC_ONNX_FLOAT || scale->count < 1) {
            dc_set_error(err, err_len, "frontend input scale '%s' is invalid", sname);
            return -1;
        }
        st->input_scale = ((const float *)scale->data)[0];
        char zname[128];
        snprintf(zname, sizeof(zname), "frontend_qdq_%d_input_zero_point", n);
        const DcOnnxTensor *zp = need_init(m, zname, err, err_len);
        if (zp == NULL || zp->data_type != DC_ONNX_UINT8 || zp->count < 1) {
            dc_set_error(err, err_len, "frontend input zero point '%s' is invalid", zname);
            return -1;
        }
        st->input_zero_point = ((const uint8_t *)zp->data)[0];

        char wsname[128], wzname[128];
        snprintf(wsname, sizeof(wsname), "frontend_qdq_%d_weight_scale", n);
        snprintf(wzname, sizeof(wzname), "frontend_qdq_%d_weight_zero_point", n);
        const DcOnnxTensor *wscale = need_init(m, wsname, err, err_len);
        const DcOnnxTensor *wzp = need_init(m, wzname, err, err_len);
        if (wscale == NULL || wscale->data_type != DC_ONNX_FLOAT ||
            wscale->count != (size_t)st->out_channels) {
            dc_set_error(err, err_len, "frontend weight scale '%s' is invalid", wsname);
            return -1;
        }
        if (wzp == NULL || wzp->data_type != DC_ONNX_INT8 ||
            wzp->count != (size_t)st->out_channels) {
            dc_set_error(err, err_len, "frontend weight zero point '%s' is invalid", wzname);
            return -1;
        }
        size_t wcount = (size_t)st->out_channels * (size_t)st->in_channels *
                        (size_t)st->kh * (size_t)st->kw;
        st->weight = (float *)dc_malloc(wcount * sizeof(float), err, err_len);
        if (st->weight == NULL) {
            return -1;
        }
        const int8_t *wq = (const int8_t *)wint->data;
        const float *ws = (const float *)wscale->data;
        const int8_t *wz = (const int8_t *)wzp->data;
        size_t per_out = wcount / (size_t)st->out_channels;
        for (int o = 0; o < st->out_channels; o++) {
            float s = ws[o];
            float z = (float)wz[o];
            for (size_t k = 0; k < per_out; k++) {
                st->weight[(size_t)o * per_out + k] =
                    ((float)wq[(size_t)o * per_out + k] - z) * s;
            }
        }
        st->weight_t = (float *)dc_malloc(wcount * sizeof(float), err, err_len);
        if (st->weight_t == NULL) {
            return -1;
        }
        for (int ky = 0; ky < st->kh; ky++) {
            for (int kx = 0; kx < st->kw; kx++) {
                for (int i = 0; i < st->in_channels; i++) {
                    float *dst = st->weight_t +
                        (((size_t)ky * (size_t)st->kw + (size_t)kx) *
                         (size_t)st->in_channels + (size_t)i) *
                        (size_t)st->out_channels;
                    for (int o = 0; o < st->out_channels; o++) {
                        dst[o] = st->weight[
                            ((size_t)o * (size_t)st->in_channels + (size_t)i) *
                            (size_t)st->kh * (size_t)st->kw +
                            (size_t)ky * (size_t)st->kw + (size_t)kx];
                    }
                }
            }
        }

        const DcOnnxNode *reshape1 = find_consumer(m, conv->outputs[0], "Reshape");
        const DcOnnxNode *inst = reshape1 ? find_consumer(m, reshape1->outputs[0],
                                                         "InstanceNormalization")
                                          : NULL;
        const DcOnnxNode *reshape2 = inst ? find_consumer(m, inst->outputs[0], "Reshape")
                                          : NULL;
        const DcOnnxNode *mul = reshape2 ? find_consumer(m, reshape2->outputs[0], "Mul")
                                         : NULL;
        const DcOnnxNode *add = mul ? find_consumer(m, mul->outputs[0], "Add") : NULL;
        if (reshape1 == NULL || inst == NULL || reshape2 == NULL ||
            mul == NULL || add == NULL) {
            dc_set_error(err, err_len, "cannot trace group norm for frontend stage %d", n);
            return -1;
        }
        if (reshape1->n_inputs != 2 || reshape1->inputs[1] == NULL) {
            dc_set_error(err, err_len, "frontend group norm reshape is malformed");
            return -1;
        }
        const DcOnnxTensor *shape = need_init(m, reshape1->inputs[1], err, err_len);
        if (shape == NULL || shape->data_type != DC_ONNX_INT64 || shape->count != 3) {
            dc_set_error(err, err_len, "frontend group norm shape is invalid");
            return -1;
        }
        const int64_t *sv = (const int64_t *)shape->data;
        if (sv[0] != 0 || sv[2] != -1 || sv[1] <= 0) {
            dc_set_error(err, err_len, "frontend group norm groups are invalid");
            return -1;
        }
        st->groups = (int)sv[1];
        if ((st->out_channels % st->groups) != 0) {
            dc_set_error(err, err_len, "frontend group count does not divide channels");
            return -1;
        }

        const char *aff_w_name = (strcmp(mul->inputs[0], reshape2->outputs[0]) == 0)
                                     ? mul->inputs[1]
                                     : mul->inputs[0];
        const char *aff_b_name = (strcmp(add->inputs[0], mul->outputs[0]) == 0)
                                     ? add->inputs[1]
                                     : add->inputs[0];
        st->affine_w = need_float_count(m, aff_w_name,
                                        (size_t)st->out_channels, err, err_len);
        st->affine_b = need_float_count(m, aff_b_name,
                                        (size_t)st->out_channels, err, err_len);
        if (st->affine_w == NULL || st->affine_b == NULL) {
            return -1;
        }

        int Ho = (H + 2 * st->ph - st->kh) / st->sh + 1;
        int Wo = (W + 2 * st->pw - st->kw) / st->sw + 1;
        if (Ho <= 0 || Wo <= 0) {
            dc_set_error(err, err_len, "frontend output is empty");
            return -1;
        }
        H = Ho;
        W = Wo;
        in_channels = st->out_channels;
        n++;
    }
    if (n == 0) {
        dc_set_error(err, err_len, "model has no frontend stages");
        return -1;
    }
    model->n_frontend = n;
    model->flat = in_channels * W;
    return 0;
}

/* Transpose [N][K] row-major weights to [K][N] for linear_nn. */
static float *transpose_nk(const float *w, int K, int N,
                           char *err, size_t err_len) {
    float *wt = (float *)dc_malloc((size_t)K * (size_t)N * sizeof(float),
                                   err, err_len);
    if (wt == NULL) {
        return NULL;
    }
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            wt[(size_t)k * (size_t)N + (size_t)n] =
                w[(size_t)n * (size_t)K + (size_t)k];
        }
    }
    return wt;
}

static int load_blocks(DcModel *model, char *err, size_t err_len) {
    const DcOnnxModel *m = &model->onnx;
    int count = 0;
    for (;;) {
        char name[128];
        snprintf(name, sizeof(name), "encoder.%d.ffn1.norm.weight", count);
        if (dc_onnx_find_init(m, name) == NULL) {
            break;
        }
        count++;
    }
    if (count == 0) {
        dc_set_error(err, err_len, "model has no encoder blocks");
        return -1;
    }
    model->blocks = count;
    model->block_data = (DcBlock *)dc_calloc((size_t)count, sizeof(DcBlock),
                                             err, err_len);
    if (model->block_data == NULL) {
        return -1;
    }

    for (int i = 0; i < count; i++) {
        DcBlock *b = &model->block_data[i];
        char p[128];
        char n1[160], n2[160];
#define NAME(fmt, ...) (snprintf(p, sizeof(p), fmt, __VA_ARGS__), p)
        b->ffn1_norm_w = need_float_count(m, NAME("encoder.%d.ffn1.norm.weight", i),
                                          (size_t)model->hidden, err, err_len);
        b->ffn1_norm_b = need_float_count(m, NAME("encoder.%d.ffn1.norm.bias", i),
                                          (size_t)model->hidden, err, err_len);
        snprintf(n1, sizeof(n1), "encoder.%d.ffn1.linear1.bias", i);
        snprintf(n2, sizeof(n2), "encoder.%d.ffn1.linear2.bias", i);
        const DcOnnxTensor *w1 = need_weight_for_bias(m, n1, err, err_len);
        const DcOnnxTensor *w2 = need_weight_for_bias(m, n2, err, err_len);
        const DcOnnxTensor *b1 = need_init(m, n1, err, err_len);
        const DcOnnxTensor *b2 = need_init(m, n2, err, err_len);
        if (w1 == NULL || w2 == NULL || b1 == NULL || b2 == NULL) {
            return -1;
        }
        if (w1->count != (size_t)model->hidden * (size_t)model->ffn_hidden ||
            w2->count != (size_t)model->ffn_hidden * (size_t)model->hidden ||
            b1->count != (size_t)model->ffn_hidden ||
            b2->count != (size_t)model->hidden) {
            dc_set_error(err, err_len, "ffn1 shape mismatch in block %d", i);
            return -1;
        }
        b->ffn1_w1 = (const float *)w1->data;
        b->ffn1_w2 = (const float *)w2->data;
        b->ffn1_b1 = (const float *)b1->data;
        b->ffn1_b2 = (const float *)b2->data;

        b->attn_norm_w = need_float_count(m, NAME("encoder.%d.attn_norm.weight", i),
                                          (size_t)model->hidden, err, err_len);
        b->attn_norm_b = need_float_count(m, NAME("encoder.%d.attn_norm.bias", i),
                                          (size_t)model->hidden, err, err_len);
        snprintf(n1, sizeof(n1), "encoder.%d.self_attn.in_proj_bias", i);
        const DcOnnxTensor *inw = need_weight_for_bias(m, n1, err, err_len);
        const DcOnnxTensor *inb = need_init(m, n1, err, err_len);
        b->out_proj_w = need_float_count(m, NAME("encoder.%d.self_attn.out_proj.weight", i),
                                         (size_t)model->hidden * (size_t)model->hidden,
                                         err, err_len);
        b->out_proj_b = need_float_count(m, NAME("encoder.%d.self_attn.out_proj.bias", i),
                                         (size_t)model->hidden, err, err_len);
        if (inw == NULL || inb == NULL || b->out_proj_w == NULL ||
            b->out_proj_b == NULL) {
            return -1;
        }
        if (inw->count != (size_t)model->hidden * 3u * (size_t)model->hidden ||
            inb->count != 3u * (size_t)model->hidden) {
            dc_set_error(err, err_len, "attention input projection shape mismatch");
            return -1;
        }
        b->in_proj_w = (const float *)inw->data;
        b->in_proj_b = (const float *)inb->data;
        b->out_proj_wt = transpose_nk(b->out_proj_w, model->hidden,
                                      model->hidden, err, err_len);
        if (b->out_proj_wt == NULL) {
            return -1;
        }

        b->conv_norm_w = need_float_count(m, NAME("encoder.%d.conv_module.norm.weight", i),
                                          (size_t)model->hidden, err, err_len);
        b->conv_norm_b = need_float_count(m, NAME("encoder.%d.conv_module.norm.bias", i),
                                          (size_t)model->hidden, err, err_len);
        b->pw1_w = need_float_count(m, NAME("encoder.%d.conv_module.pointwise_in.weight", i),
                                    2u * (size_t)model->hidden * (size_t)model->hidden,
                                    err, err_len);
        b->pw1_b = need_float_count(m, NAME("encoder.%d.conv_module.pointwise_in.bias", i),
                                    2u * (size_t)model->hidden, err, err_len);
        const DcOnnxTensor *dwt = need_init(m, NAME("encoder.%d.conv_module.depthwise.weight", i),
                                            err, err_len);
        const DcOnnxTensor *dwb = need_init(m, NAME("encoder.%d.conv_module.depthwise.bias", i),
                                            err, err_len);
        if (b->pw1_w == NULL || b->pw1_b == NULL || dwt == NULL || dwb == NULL) {
            return -1;
        }
        b->pw1_wt = transpose_nk(b->pw1_w, model->hidden, 2 * model->hidden,
                                 err, err_len);
        if (b->pw1_wt == NULL) {
            return -1;
        }
        if (dwt->data_type != DC_ONNX_FLOAT || dwt->rank < 2) {
            dc_set_error(err, err_len, "depthwise weight shape is invalid");
            return -1;
        }
        b->dw_kernel = (int)dwt->dims[dwt->rank - 1];
        if (dwt->count != (size_t)model->hidden * (size_t)b->dw_kernel ||
            dwb->count != (size_t)model->hidden) {
            dc_set_error(err, err_len, "depthwise convolution shape mismatch");
            return -1;
        }
        b->dw_w = (const float *)dwt->data;
        b->dw_b = (const float *)dwb->data;
        b->pw2_w = need_float_count(m, NAME("encoder.%d.conv_module.pointwise_out.weight", i),
                                    (size_t)model->hidden * (size_t)model->hidden,
                                    err, err_len);
        b->pw2_b = need_float_count(m, NAME("encoder.%d.conv_module.pointwise_out.bias", i),
                                    (size_t)model->hidden, err, err_len);
        if (b->pw2_w == NULL || b->pw2_b == NULL) {
            return -1;
        }
        b->pw2_wt = transpose_nk(b->pw2_w, model->hidden, model->hidden,
                                 err, err_len);
        if (b->pw2_wt == NULL) {
            return -1;
        }

        b->ffn2_norm_w = need_float_count(m, NAME("encoder.%d.ffn2.norm.weight", i),
                                          (size_t)model->hidden, err, err_len);
        b->ffn2_norm_b = need_float_count(m, NAME("encoder.%d.ffn2.norm.bias", i),
                                          (size_t)model->hidden, err, err_len);
        snprintf(n1, sizeof(n1), "encoder.%d.ffn2.linear1.bias", i);
        snprintf(n2, sizeof(n2), "encoder.%d.ffn2.linear2.bias", i);
        const DcOnnxTensor *f2w1 = need_weight_for_bias(m, n1, err, err_len);
        const DcOnnxTensor *f2w2 = need_weight_for_bias(m, n2, err, err_len);
        const DcOnnxTensor *f2b1 = need_init(m, n1, err, err_len);
        const DcOnnxTensor *f2b2 = need_init(m, n2, err, err_len);
        if (f2w1 == NULL || f2w2 == NULL || f2b1 == NULL || f2b2 == NULL) {
            return -1;
        }
        if (f2w1->count != (size_t)model->hidden * (size_t)model->ffn_hidden ||
            f2w2->count != (size_t)model->ffn_hidden * (size_t)model->hidden ||
            f2b1->count != (size_t)model->ffn_hidden ||
            f2b2->count != (size_t)model->hidden) {
            dc_set_error(err, err_len, "ffn2 shape mismatch in block %d", i);
            return -1;
        }
        b->ffn2_w1 = (const float *)f2w1->data;
        b->ffn2_w2 = (const float *)f2w2->data;
        b->ffn2_b1 = (const float *)f2b1->data;
        b->ffn2_b2 = (const float *)f2b2->data;

        b->final_norm_w = need_float_count(m, NAME("encoder.%d.final_norm.weight", i),
                                           (size_t)model->hidden, err, err_len);
        b->final_norm_b = need_float_count(m, NAME("encoder.%d.final_norm.bias", i),
                                           (size_t)model->hidden, err, err_len);
        if (b->ffn1_norm_w == NULL || b->ffn1_norm_b == NULL ||
            b->ffn2_norm_w == NULL || b->ffn2_norm_b == NULL ||
            b->attn_norm_w == NULL || b->attn_norm_b == NULL ||
            b->conv_norm_w == NULL || b->conv_norm_b == NULL ||
            b->final_norm_w == NULL || b->final_norm_b == NULL) {
            return -1;
        }
#undef NAME
    }
    return 0;
}

int dc_model_load(const char *onnx_path, const DcMetadata *meta,
                  DcModel *model, char *err, size_t err_len) {
    memset(model, 0, sizeof(*model));
    model->meta = *meta;
    model->input_bins = meta->frequency_bins;
    model->classes = meta->num_classes;
    model->blank_index = meta->blank_index;
    model->n_chars = meta->n_chars;
    memcpy(model->chars, meta->chars, sizeof(model->chars));
    model->space_index = -1;
    for (int i = 0; i < model->n_chars; i++) {
        if (model->chars[i] == ' ') {
            model->space_index = i;
            break;
        }
    }

    if (dc_onnx_load(onnx_path, &model->onnx, err, err_len) != 0) {
        return -1;
    }

    const DcOnnxTensor *inp = need_weight_for_bias(&model->onnx,
                                                   "input_projection.bias",
                                                   err, err_len);
    const DcOnnxTensor *inpb = need_init(&model->onnx, "input_projection.bias",
                                         err, err_len);
    if (inp == NULL || inpb == NULL) {
        dc_model_free(model);
        return -1;
    }
    if (inp->rank != 2 || inp->data_type != DC_ONNX_FLOAT) {
        dc_set_error(err, err_len, "input projection weight has wrong shape");
        dc_model_free(model);
        return -1;
    }
    model->flat = (int)inp->dims[0];
    model->hidden = (int)inp->dims[1];
    model->input_proj_w = (const float *)inp->data;
    model->input_proj_b = (const float *)inpb->data;
    if (inpb->data_type != DC_ONNX_FLOAT || inpb->count != (size_t)model->hidden) {
        dc_set_error(err, err_len, "input_projection.bias has wrong shape");
        dc_model_free(model);
        return -1;
    }

    model->input_norm_w = need_float_count(&model->onnx, "input_norm.weight",
                                           (size_t)model->hidden, err, err_len);
    model->input_norm_b = need_float_count(&model->onnx, "input_norm.bias",
                                           (size_t)model->hidden, err, err_len);
    if (model->input_norm_w == NULL || model->input_norm_b == NULL) {
        dc_model_free(model);
        return -1;
    }

    model->posenc_exp = need_float_count(&model->onnx, "exp",
                                         (size_t)model->hidden / 2u, err, err_len);
    if (model->posenc_exp == NULL) {
        dc_model_free(model);
        return -1;
    }

    if (load_frontend(model, err, err_len) != 0) {
        dc_model_free(model);
        return -1;
    }

    /* Derive the head count from the single integer scalar Mul in the graph. */
    int heads = 0;
    for (int i = 0; i < model->onnx.n_nodes; i++) {
        const DcOnnxNode *n = &model->onnx.nodes[i];
        if (strcmp(n->op_type, "Mul") != 0) {
            continue;
        }
        for (int j = 0; j < n->n_inputs; j++) {
            const DcOnnxTensor *t = dc_onnx_find_init(&model->onnx, n->inputs[j]);
            if (t == NULL || t->data_type != DC_ONNX_INT64 || t->count != 1) {
                continue;
            }
            int64_t v = ((const int64_t *)t->data)[0];
            if (v > 2 && v < model->hidden && (model->hidden % (int)v) == 0) {
                if (heads != 0 && heads != (int)v) {
                    dc_set_error(err, err_len, "ambiguous attention head count");
                    dc_model_free(model);
                    return -1;
                }
                heads = (int)v;
            }
        }
    }
    if (heads <= 0) {
        dc_set_error(err, err_len, "cannot determine attention head count");
        dc_model_free(model);
        return -1;
    }
    model->heads = heads;
    model->head_dim = model->hidden / heads;

    /* ffn_hidden is the length of the first FFN bias. */
    const DcOnnxTensor *ffnb = need_init(&model->onnx,
                                         "encoder.0.ffn1.linear1.bias",
                                         err, err_len);
    if (ffnb == NULL || ffnb->count == 0 || ffnb->data_type != DC_ONNX_FLOAT) {
        dc_set_error(err, err_len, "cannot determine FFN hidden size");
        dc_model_free(model);
        return -1;
    }
    model->ffn_hidden = (int)ffnb->count;
    if (model->ffn_hidden != 2 * model->hidden) {
        dc_set_error(err, err_len, "unexpected FFN expansion factor");
        dc_model_free(model);
        return -1;
    }

    if (load_blocks(model, err, err_len) != 0) {
        dc_model_free(model);
        return -1;
    }

    model->out_norm_w = need_float_count(&model->onnx, "output_norm.weight",
                                         (size_t)model->hidden, err, err_len);
    model->out_norm_b = need_float_count(&model->onnx, "output_norm.bias",
                                         (size_t)model->hidden, err, err_len);
    if (model->out_norm_w == NULL || model->out_norm_b == NULL) {
        dc_model_free(model);
        return -1;
    }

    const DcOnnxTensor *cls_w = need_weight_for_bias(&model->onnx, "classifier.bias",
                                                      err, err_len);
    const DcOnnxTensor *cls_b = need_init(&model->onnx, "classifier.bias",
                                          err, err_len);
    if (cls_w == NULL || cls_b == NULL) {
        dc_model_free(model);
        return -1;
    }
    if (cls_w->count != (size_t)model->hidden * (size_t)model->classes ||
        cls_b->count != (size_t)model->classes) {
        dc_set_error(err, err_len, "classifier shape mismatch");
        dc_model_free(model);
        return -1;
    }
    model->cls_w = (const float *)cls_w->data;
    model->cls_b = (const float *)cls_b->data;

    if (model->flat != (int)inp->dims[0]) {
        dc_set_error(err, err_len, "frontend/projection size mismatch");
        dc_model_free(model);
        return -1;
    }
    return 0;
}

void dc_model_free(DcModel *model) {
    if (model == NULL) {
        return;
    }
    for (int i = 0; i < model->n_frontend; i++) {
        free(model->frontend[i].weight);
        free(model->frontend[i].weight_t);
    }
    if (model->block_data != NULL) {
        for (int i = 0; i < model->blocks; i++) {
            free(model->block_data[i].out_proj_wt);
            free(model->block_data[i].pw1_wt);
            free(model->block_data[i].pw2_wt);
        }
    }
    free(model->block_data);
    dc_onnx_free(&model->onnx);
    memset(model, 0, sizeof(*model));
}

static uint32_t hash_float(const float *data, size_t count) {
    return dc_fnv1a(data, count * sizeof(float));
}

void dc_model_info(const DcModel *model, FILE *out) {
    fprintf(out, "hidden=%d input_bins=%d flat=%d blocks=%d heads=%d head_dim=%d\n",
            model->hidden, model->input_bins, model->flat, model->blocks,
            model->heads, model->head_dim);
    fprintf(out, "ffn_hidden=%d classes=%d blank_index=%d space_index=%d\n",
            model->ffn_hidden, model->classes, model->blank_index,
            model->space_index);
    fprintf(out, "frontend=%d\n", model->n_frontend);
    for (int i = 0; i < model->n_frontend; i++) {
        const DcFrontendStage *s = &model->frontend[i];
        fprintf(out, "  stage%d out=%d in=%d k=%dx%d stride=%dx%d pad=%dx%d groups=%d\n",
                i, s->out_channels, s->in_channels, s->kh, s->kw, s->sh, s->sw,
                s->ph, s->pw, s->groups);
    }
    fprintf(out, "weights_fnv=%08x\n", hash_float(model->input_proj_w,
                                                  (size_t)model->flat * model->hidden));
    fprintf(out, "cls_fnv=%08x\n", hash_float(model->cls_w,
                                               (size_t)model->hidden * model->classes));
    for (int i = 0; i < model->blocks; i++) {
        const DcBlock *b = &model->block_data[i];
        uint32_t h = hash_float(b->ffn1_w1,
                                (size_t)model->hidden * model->ffn_hidden);
        h ^= hash_float(b->in_proj_w,
                        3u * (size_t)model->hidden * model->hidden);
        h ^= hash_float(b->dw_w, (size_t)model->hidden * b->dw_kernel);
        h ^= hash_float(b->ffn2_w1,
                        (size_t)model->hidden * model->ffn_hidden);
        fprintf(out, "  block%d_fnv=%08x dw_kernel=%d\n", i, h, b->dw_kernel);
    }
}

static void quantize_input(const float *x, size_t n, float scale, uint8_t zp,
                           float *out) {
    for (size_t i = 0; i < n; i++) {
        float q = nearbyintf(x[i] / scale) + (float)zp;
        if (q < 0.0f) q = 0.0f;
        if (q > 255.0f) q = 255.0f;
        out[i] = (q - (float)zp) * scale;
    }
}

/* Channels-last conv: xpad is [H+2ph][W+2pw][in_c], wt is
 * [kh][kw][in_c][out_c], y is [Ho][Wo][out_c]. */
static void conv2d_c(const float *restrict xpad, const float *restrict wt,
                     float *restrict y, const DcFrontendStage *st,
                     int Ho, int Wo, int Wp) {
    int O = st->out_channels;
    int Ci = st->in_channels;
    int kh = st->kh, kw = st->kw;
    int sh = st->sh, sw = st->sw;
    for (int oy = 0; oy < Ho; oy++) {
        for (int ox = 0; ox < Wo; ox++) {
            float *restrict yp = y + ((size_t)oy * (size_t)Wo + (size_t)ox) *
                                     (size_t)O;
            for (int o = 0; o < O; o++) {
                yp[o] = 0.0f;
            }
            for (int ky = 0; ky < kh; ky++) {
                for (int kx = 0; kx < kw; kx++) {
                    const float *xp = xpad +
                        (((size_t)(oy * sh + ky) * (size_t)Wp +
                          (size_t)(ox * sw + kx)) * (size_t)Ci);
                    for (int i = 0; i < Ci; i++) {
                        float xv = xp[i];
                        const float *restrict wv = wt +
                            ((((size_t)ky * (size_t)kw + (size_t)kx) *
                              (size_t)Ci + (size_t)i) * (size_t)O);
                        for (int o = 0; o < O; o++) {
                            yp[o] += xv * wv[o];
                        }
                    }
                }
            }
        }
    }
}

#ifdef DC_HAVE_X86_SIMD
__attribute__((target("avx2")))
static void conv2d_avx2(const float *restrict xpad, const float *restrict wt,
                        float *restrict y, const DcFrontendStage *st,
                        int Ho, int Wo, int Wp) {
    int O = st->out_channels;
    int Ci = st->in_channels;
    int kh = st->kh, kw = st->kw;
    int sh = st->sh, sw = st->sw;
    for (int oy = 0; oy < Ho; oy++) {
        int ox = 0;
        for (; ox + 8 <= Wo; ox += 8) {
            for (int ob = 0; ob < O; ob += 8) {
                __m256 acc[8];
                for (int p = 0; p < 8; p++) {
                    acc[p] = _mm256_setzero_ps();
                }
                for (int ky = 0; ky < kh; ky++) {
                    for (int kx = 0; kx < kw; kx++) {
                        const float *xp = xpad +
                            (((size_t)(oy * sh + ky) * (size_t)Wp +
                              (size_t)(ox * sw + kx)) * (size_t)Ci);
                        for (int i = 0; i < Ci; i++) {
                            __m256 wv = _mm256_loadu_ps(
                                wt + ((((size_t)ky * (size_t)kw + (size_t)kx) *
                                       (size_t)Ci + (size_t)i) * (size_t)O) +
                                (size_t)ob);
                            for (int p = 0; p < 8; p++) {
                                __m256 xv = _mm256_broadcast_ss(
                                    xp + (size_t)p * (size_t)sw * (size_t)Ci +
                                    (size_t)i);
                                acc[p] = _mm256_add_ps(acc[p],
                                                       _mm256_mul_ps(xv, wv));
                            }
                        }
                    }
                }
                for (int p = 0; p < 8; p++) {
                    _mm256_storeu_ps(
                        y + (((size_t)oy * (size_t)Wo + (size_t)(ox + p)) *
                             (size_t)O) + (size_t)ob, acc[p]);
                }
            }
        }
        for (; ox < Wo; ox++) {
            for (int ob = 0; ob < O; ob += 8) {
                __m256 acc = _mm256_setzero_ps();
                for (int ky = 0; ky < kh; ky++) {
                    for (int kx = 0; kx < kw; kx++) {
                        const float *xp = xpad +
                            (((size_t)(oy * sh + ky) * (size_t)Wp +
                              (size_t)(ox * sw + kx)) * (size_t)Ci);
                        for (int i = 0; i < Ci; i++) {
                            __m256 wv = _mm256_loadu_ps(
                                wt + ((((size_t)ky * (size_t)kw + (size_t)kx) *
                                       (size_t)Ci + (size_t)i) * (size_t)O) +
                                (size_t)ob);
                            __m256 xv = _mm256_broadcast_ss(xp + (size_t)i);
                            acc = _mm256_add_ps(acc, _mm256_mul_ps(xv, wv));
                        }
                    }
                }
                _mm256_storeu_ps(
                    y + (((size_t)oy * (size_t)Wo + (size_t)ox) * (size_t)O) +
                    (size_t)ob, acc);
            }
        }
    }
}

__attribute__((target("avx512f")))
static void conv2d_avx512(const float *restrict xpad, const float *restrict wt,
                          float *restrict y, const DcFrontendStage *st,
                          int Ho, int Wo, int Wp) {
    int O = st->out_channels;
    int Ci = st->in_channels;
    int kh = st->kh, kw = st->kw;
    int sh = st->sh, sw = st->sw;
    for (int oy = 0; oy < Ho; oy++) {
        int ox = 0;
        for (; ox + 8 <= Wo; ox += 8) {
            for (int ob = 0; ob < O; ob += 16) {
                __m512 acc[8];
                for (int p = 0; p < 8; p++) {
                    acc[p] = _mm512_setzero_ps();
                }
                for (int ky = 0; ky < kh; ky++) {
                    for (int kx = 0; kx < kw; kx++) {
                        const float *xp = xpad +
                            (((size_t)(oy * sh + ky) * (size_t)Wp +
                              (size_t)(ox * sw + kx)) * (size_t)Ci);
                        for (int i = 0; i < Ci; i++) {
                            __m512 wv = _mm512_loadu_ps(
                                wt + ((((size_t)ky * (size_t)kw + (size_t)kx) *
                                       (size_t)Ci + (size_t)i) * (size_t)O) +
                                (size_t)ob);
                            for (int p = 0; p < 8; p++) {
                                __m512 xv = _mm512_set1_ps(
                                    xp[(size_t)p * (size_t)sw * (size_t)Ci +
                                       (size_t)i]);
                                acc[p] = _mm512_add_ps(acc[p],
                                                       _mm512_mul_ps(xv, wv));
                            }
                        }
                    }
                }
                for (int p = 0; p < 8; p++) {
                    _mm512_storeu_ps(
                        y + (((size_t)oy * (size_t)Wo + (size_t)(ox + p)) *
                             (size_t)O) + (size_t)ob, acc[p]);
                }
            }
        }
        for (; ox < Wo; ox++) {
            for (int ob = 0; ob < O; ob += 16) {
                __m512 acc = _mm512_setzero_ps();
                for (int ky = 0; ky < kh; ky++) {
                    for (int kx = 0; kx < kw; kx++) {
                        const float *xp = xpad +
                            (((size_t)(oy * sh + ky) * (size_t)Wp +
                              (size_t)(ox * sw + kx)) * (size_t)Ci);
                        for (int i = 0; i < Ci; i++) {
                            __m512 wv = _mm512_loadu_ps(
                                wt + ((((size_t)ky * (size_t)kw + (size_t)kx) *
                                       (size_t)Ci + (size_t)i) * (size_t)O) +
                                (size_t)ob);
                            __m512 xv = _mm512_set1_ps(xp[(size_t)i]);
                            acc = _mm512_add_ps(acc, _mm512_mul_ps(xv, wv));
                        }
                    }
                }
                _mm512_storeu_ps(
                    y + (((size_t)oy * (size_t)Wo + (size_t)ox) * (size_t)O) +
                    (size_t)ob, acc);
            }
        }
    }
}
#endif

static int conv2d(const float *x, int in_c, int H, int W,
                  const DcFrontendStage *st, float *y, int Ho, int Wo,
                  char *err, size_t err_len) {
    int ph = st->ph, pw = st->pw;
    int Hp = H + 2 * ph;
    int Wp = W + 2 * pw;
    int O = st->out_channels;
    float *xpad = (float *)dc_calloc((size_t)Hp * (size_t)Wp * (size_t)in_c,
                                     sizeof(float), err, err_len);
    float *ycl = (float *)dc_malloc((size_t)Ho * (size_t)Wo * (size_t)O *
                                    sizeof(float), err, err_len);
    if (xpad == NULL || ycl == NULL) {
        free(xpad);
        free(ycl);
        return -1;
    }
    for (int iy = 0; iy < H; iy++) {
        for (int ix = 0; ix < W; ix++) {
            float *dst = xpad +
                (((size_t)(iy + ph) * (size_t)Wp + (size_t)(ix + pw)) *
                 (size_t)in_c);
            for (int c = 0; c < in_c; c++) {
                dst[c] = x[(((size_t)c * (size_t)H + (size_t)iy) *
                            (size_t)W + (size_t)ix)];
            }
        }
    }

    const float *wt = st->weight_t;
    int used_isa = 0;
#ifdef DC_HAVE_X86_SIMD
    const char *isa = getenv("DEEPCW_SIMD");
    if (__builtin_cpu_supports("avx512f") && O % 16 == 0 &&
        (isa == NULL || strcmp(isa, "avx512") == 0)) {
        conv2d_avx512(xpad, wt, ycl, st, Ho, Wo, Wp);
        used_isa = 1;
    } else if (__builtin_cpu_supports("avx2") && O % 8 == 0 &&
               (isa == NULL || strcmp(isa, "avx2") == 0)) {
        conv2d_avx2(xpad, wt, ycl, st, Ho, Wo, Wp);
        used_isa = 1;
    }
#endif
    if (!used_isa) {
        conv2d_c(xpad, wt, ycl, st, Ho, Wo, Wp);
    }

    for (int oy = 0; oy < Ho; oy++) {
        for (int ox = 0; ox < Wo; ox++) {
            const float *src = ycl +
                ((size_t)oy * (size_t)Wo + (size_t)ox) * (size_t)O;
            for (int o = 0; o < O; o++) {
                y[(((size_t)o * (size_t)Ho + (size_t)oy) * (size_t)Wo +
                   (size_t)ox)] = src[o];
            }
        }
    }
    free(xpad);
    free(ycl);
    return 0;
}

static void groupnorm_relu(float *x, int C, int H, int W, int groups,
                           const float *aff_w, const float *aff_b) {
    int per_group = C / groups;
    size_t spatial = (size_t)H * (size_t)W;
    for (int g = 0; g < groups; g++) {
        double sum = 0.0;
        double sumsq = 0.0;
        size_t n = (size_t)per_group * spatial;
        for (int c = 0; c < per_group; c++) {
            const float *p = x + (size_t)(g * per_group + c) * spatial;
            for (size_t i = 0; i < spatial; i++) {
                double v = p[i];
                sum += v;
                sumsq += v * v;
            }
        }
        double mean = sum / (double)n;
        double var = sumsq / (double)n - mean * mean;
        if (var < 0.0) var = 0.0;
        double inv = 1.0 / sqrt(var + 1e-5);
        for (int c = 0; c < per_group; c++) {
            int ci = g * per_group + c;
            float *p = x + (size_t)ci * spatial;
            float aw = aff_w[ci];
            float ab = aff_b[ci];
            for (size_t i = 0; i < spatial; i++) {
                float v = (float)(((double)p[i] - mean) * inv);
                v = v * aw + ab;
                p[i] = v > 0.0f ? v : 0.0f;
            }
        }
    }
}

static void layernorm_rows(const float *x, float *y, int T, int C,
                           const float *w, const float *b, float eps) {
    for (int t = 0; t < T; t++) {
        const float *xp = x + (size_t)t * C;
        float *yp = y + (size_t)t * C;
        double sum = 0.0;
        double sumsq = 0.0;
        for (int c = 0; c < C; c++) {
            double v = xp[c];
            sum += v;
            sumsq += v * v;
        }
        double mean = sum / (double)C;
        double var = sumsq / (double)C - mean * mean;
        if (var < 0.0) var = 0.0;
        double inv = 1.0 / sqrt(var + (double)eps);
        for (int c = 0; c < C; c++) {
            yp[c] = (float)(((double)xp[c] - mean) * inv) * w[c] + b[c];
        }
    }
}

/* y[t*N+n] = sum_k x[t*K+k] * w[k*N+n] + b[n] */
static float dot_nt(const float *xp, const float *w, int K, int N, int n,
                    float init) {
    float sum = init;
    for (int k = 0; k < K; k++) {
        sum += xp[k] * w[(size_t)k * N + (size_t)n];
    }
    return sum;
}

/* Portable 4x4-blocked fallback; GCC vectorises the n block with SSE2. */
static void linear_nt_c(const float *x, int T, int K, const float *w, int N,
                        const float *b, float *y) {
    int t = 0;
    for (; t + 4 <= T; t += 4) {
        const float *x0 = x + (size_t)(t + 0) * K;
        const float *x1 = x + (size_t)(t + 1) * K;
        const float *x2 = x + (size_t)(t + 2) * K;
        const float *x3 = x + (size_t)(t + 3) * K;
        int n = 0;
        for (; n + 4 <= N; n += 4) {
            float a0 = b ? b[n + 0] : 0.0f;
            float a1 = b ? b[n + 1] : 0.0f;
            float a2 = b ? b[n + 2] : 0.0f;
            float a3 = b ? b[n + 3] : 0.0f;
            float c0 = a0, c1 = a1, c2 = a2, c3 = a3;
            float d0 = a0, d1 = a1, d2 = a2, d3 = a3;
            float e0 = a0, e1 = a1, e2 = a2, e3 = a3;
            for (int k = 0; k < K; k++) {
                const float *wk = w + (size_t)k * N + n;
                float w0 = wk[0], w1 = wk[1], w2 = wk[2], w3 = wk[3];
                float v;
                v = x0[k]; a0 += v * w0; a1 += v * w1; a2 += v * w2; a3 += v * w3;
                v = x1[k]; c0 += v * w0; c1 += v * w1; c2 += v * w2; c3 += v * w3;
                v = x2[k]; d0 += v * w0; d1 += v * w1; d2 += v * w2; d3 += v * w3;
                v = x3[k]; e0 += v * w0; e1 += v * w1; e2 += v * w2; e3 += v * w3;
            }
            float *y0 = y + (size_t)(t + 0) * N + n;
            float *y1 = y + (size_t)(t + 1) * N + n;
            float *y2 = y + (size_t)(t + 2) * N + n;
            float *y3 = y + (size_t)(t + 3) * N + n;
            y0[0] = a0; y0[1] = a1; y0[2] = a2; y0[3] = a3;
            y1[0] = c0; y1[1] = c1; y1[2] = c2; y1[3] = c3;
            y2[0] = d0; y2[1] = d1; y2[2] = d2; y2[3] = d3;
            y3[0] = e0; y3[1] = e1; y3[2] = e2; y3[3] = e3;
        }
        for (; n < N; n++) {
            float bn = b ? b[n] : 0.0f;
            y[(size_t)(t + 0) * N + n] = dot_nt(x0, w, K, N, n, bn);
            y[(size_t)(t + 1) * N + n] = dot_nt(x1, w, K, N, n, bn);
            y[(size_t)(t + 2) * N + n] = dot_nt(x2, w, K, N, n, bn);
            y[(size_t)(t + 3) * N + n] = dot_nt(x3, w, K, N, n, bn);
        }
    }
    for (; t < T; t++) {
        const float *xp = x + (size_t)t * K;
        float *yp = y + (size_t)t * N;
        for (int n = 0; n < N; n++) {
            yp[n] = dot_nt(xp, w, K, N, n, b ? b[n] : 0.0f);
        }
    }
}

#ifdef DC_HAVE_X86_SIMD
__attribute__((target("avx2")))
static void linear_nt_avx2(const float *x, int T, int K, const float *w, int N,
                           const float *b, float *y) {
    int t = 0;
    for (; t + 4 <= T; t += 4) {
        const float *x0 = x + (size_t)(t + 0) * K;
        const float *x1 = x + (size_t)(t + 1) * K;
        const float *x2 = x + (size_t)(t + 2) * K;
        const float *x3 = x + (size_t)(t + 3) * K;
        int n = 0;
        for (; n + 8 <= N; n += 8) {
            __m256 a = b ? _mm256_loadu_ps(b + n) : _mm256_setzero_ps();
            __m256 c = a, d = a, e = a;
            for (int k = 0; k < K; k++) {
                __m256 wv = _mm256_loadu_ps(w + (size_t)k * N + n);
                a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_broadcast_ss(x0 + k), wv));
                c = _mm256_add_ps(c, _mm256_mul_ps(_mm256_broadcast_ss(x1 + k), wv));
                d = _mm256_add_ps(d, _mm256_mul_ps(_mm256_broadcast_ss(x2 + k), wv));
                e = _mm256_add_ps(e, _mm256_mul_ps(_mm256_broadcast_ss(x3 + k), wv));
            }
            _mm256_storeu_ps(y + (size_t)(t + 0) * N + n, a);
            _mm256_storeu_ps(y + (size_t)(t + 1) * N + n, c);
            _mm256_storeu_ps(y + (size_t)(t + 2) * N + n, d);
            _mm256_storeu_ps(y + (size_t)(t + 3) * N + n, e);
        }
        for (; n < N; n++) {
            float bn = b ? b[n] : 0.0f;
            y[(size_t)(t + 0) * N + n] = dot_nt(x0, w, K, N, n, bn);
            y[(size_t)(t + 1) * N + n] = dot_nt(x1, w, K, N, n, bn);
            y[(size_t)(t + 2) * N + n] = dot_nt(x2, w, K, N, n, bn);
            y[(size_t)(t + 3) * N + n] = dot_nt(x3, w, K, N, n, bn);
        }
    }
    for (; t < T; t++) {
        const float *xp = x + (size_t)t * K;
        float *yp = y + (size_t)t * N;
        for (int n = 0; n < N; n++) {
            yp[n] = dot_nt(xp, w, K, N, n, b ? b[n] : 0.0f);
        }
    }
}

__attribute__((target("avx512f")))
static void linear_nt_avx512(const float *x, int T, int K, const float *w, int N,
                             const float *b, float *y) {
    int t = 0;
    for (; t + 4 <= T; t += 4) {
        const float *x0 = x + (size_t)(t + 0) * K;
        const float *x1 = x + (size_t)(t + 1) * K;
        const float *x2 = x + (size_t)(t + 2) * K;
        const float *x3 = x + (size_t)(t + 3) * K;
        int n = 0;
        for (; n + 16 <= N; n += 16) {
            __m512 a = b ? _mm512_loadu_ps(b + n) : _mm512_setzero_ps();
            __m512 c = a, d = a, e = a;
            for (int k = 0; k < K; k++) {
                __m512 wv = _mm512_loadu_ps(w + (size_t)k * N + n);
                a = _mm512_add_ps(a, _mm512_mul_ps(_mm512_set1_ps(x0[k]), wv));
                c = _mm512_add_ps(c, _mm512_mul_ps(_mm512_set1_ps(x1[k]), wv));
                d = _mm512_add_ps(d, _mm512_mul_ps(_mm512_set1_ps(x2[k]), wv));
                e = _mm512_add_ps(e, _mm512_mul_ps(_mm512_set1_ps(x3[k]), wv));
            }
            _mm512_storeu_ps(y + (size_t)(t + 0) * N + n, a);
            _mm512_storeu_ps(y + (size_t)(t + 1) * N + n, c);
            _mm512_storeu_ps(y + (size_t)(t + 2) * N + n, d);
            _mm512_storeu_ps(y + (size_t)(t + 3) * N + n, e);
        }
        for (; n < N; n++) {
            float bn = b ? b[n] : 0.0f;
            y[(size_t)(t + 0) * N + n] = dot_nt(x0, w, K, N, n, bn);
            y[(size_t)(t + 1) * N + n] = dot_nt(x1, w, K, N, n, bn);
            y[(size_t)(t + 2) * N + n] = dot_nt(x2, w, K, N, n, bn);
            y[(size_t)(t + 3) * N + n] = dot_nt(x3, w, K, N, n, bn);
        }
    }
    for (; t < T; t++) {
        const float *xp = x + (size_t)t * K;
        float *yp = y + (size_t)t * N;
        for (int n = 0; n < N; n++) {
            yp[n] = dot_nt(xp, w, K, N, n, b ? b[n] : 0.0f);
        }
    }
}
#endif

/* DEEPCW_SIMD=scalar|avx2|avx512 forces a path for testing/benchmarking. */
static void linear_nt(const float *x, int T, int K, const float *w, int N,
                      const float *b, float *y) {
#ifdef DC_HAVE_X86_SIMD
    const char *isa = getenv("DEEPCW_SIMD");
    if (__builtin_cpu_supports("avx512f") &&
        (isa == NULL || strcmp(isa, "avx512") == 0)) {
        linear_nt_avx512(x, T, K, w, N, b, y);
        return;
    }
    if (__builtin_cpu_supports("avx2") &&
        (isa == NULL || strcmp(isa, "avx2") == 0)) {
        linear_nt_avx2(x, T, K, w, N, b, y);
        return;
    }
#endif
    linear_nt_c(x, T, K, w, N, b, y);
}

/* y[t*N+n] = sum_k x[t*K+k] * wt[k*N+n] + b[n] */
static void linear_nn_c(const float *x, int T, int K, const float *wt, int N,
                        const float *b, float *y) {
    int t = 0;
    for (; t + 4 <= T; t += 4) {
        const float *x0 = x + (size_t)(t + 0) * K;
        const float *x1 = x + (size_t)(t + 1) * K;
        const float *x2 = x + (size_t)(t + 2) * K;
        const float *x3 = x + (size_t)(t + 3) * K;
        int n = 0;
        for (; n + 4 <= N; n += 4) {
            float a0 = b ? b[n + 0] : 0.0f;
            float a1 = b ? b[n + 1] : 0.0f;
            float a2 = b ? b[n + 2] : 0.0f;
            float a3 = b ? b[n + 3] : 0.0f;
            float c0 = a0, c1 = a1, c2 = a2, c3 = a3;
            float d0 = a0, d1 = a1, d2 = a2, d3 = a3;
            float e0 = a0, e1 = a1, e2 = a2, e3 = a3;
            for (int k = 0; k < K; k++) {
                const float *wk = wt + (size_t)k * N + n;
                float w0 = wk[0], w1 = wk[1], w2 = wk[2], w3 = wk[3];
                float v;
                v = x0[k]; a0 += v * w0; a1 += v * w1; a2 += v * w2; a3 += v * w3;
                v = x1[k]; c0 += v * w0; c1 += v * w1; c2 += v * w2; c3 += v * w3;
                v = x2[k]; d0 += v * w0; d1 += v * w1; d2 += v * w2; d3 += v * w3;
                v = x3[k]; e0 += v * w0; e1 += v * w1; e2 += v * w2; e3 += v * w3;
            }
            float *y0 = y + (size_t)(t + 0) * N + n;
            float *y1 = y + (size_t)(t + 1) * N + n;
            float *y2 = y + (size_t)(t + 2) * N + n;
            float *y3 = y + (size_t)(t + 3) * N + n;
            y0[0] = a0; y0[1] = a1; y0[2] = a2; y0[3] = a3;
            y1[0] = c0; y1[1] = c1; y1[2] = c2; y1[3] = c3;
            y2[0] = d0; y2[1] = d1; y2[2] = d2; y2[3] = d3;
            y3[0] = e0; y3[1] = e1; y3[2] = e2; y3[3] = e3;
        }
        const float *rows[4] = {x0, x1, x2, x3};
        for (; n < N; n++) {
            for (int r = 0; r < 4; r++) {
                float s = b ? b[n] : 0.0f;
                for (int k = 0; k < K; k++) {
                    s += rows[r][k] * wt[(size_t)k * N + n];
                }
                y[(size_t)(t + r) * N + n] = s;
            }
        }
    }
    for (; t < T; t++) {
        const float *xp = x + (size_t)t * K;
        float *yp = y + (size_t)t * N;
        for (int n = 0; n < N; n++) {
            float s = b ? b[n] : 0.0f;
            for (int k = 0; k < K; k++) {
                s += xp[k] * wt[(size_t)k * N + n];
            }
            yp[n] = s;
        }
    }
}

#ifdef DC_HAVE_X86_SIMD
__attribute__((target("avx2")))
static void linear_nn_avx2(const float *x, int T, int K, const float *wt, int N,
                           const float *b, float *y) {
    int t = 0;
    for (; t + 4 <= T; t += 4) {
        const float *x0 = x + (size_t)(t + 0) * K;
        const float *x1 = x + (size_t)(t + 1) * K;
        const float *x2 = x + (size_t)(t + 2) * K;
        const float *x3 = x + (size_t)(t + 3) * K;
        int n = 0;
        for (; n + 8 <= N; n += 8) {
            __m256 a = b ? _mm256_loadu_ps(b + n) : _mm256_setzero_ps();
            __m256 c = a, d = a, e = a;
            for (int k = 0; k < K; k++) {
                __m256 wv = _mm256_loadu_ps(wt + (size_t)k * N + n);
                a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_broadcast_ss(x0 + k), wv));
                c = _mm256_add_ps(c, _mm256_mul_ps(_mm256_broadcast_ss(x1 + k), wv));
                d = _mm256_add_ps(d, _mm256_mul_ps(_mm256_broadcast_ss(x2 + k), wv));
                e = _mm256_add_ps(e, _mm256_mul_ps(_mm256_broadcast_ss(x3 + k), wv));
            }
            _mm256_storeu_ps(y + (size_t)(t + 0) * N + n, a);
            _mm256_storeu_ps(y + (size_t)(t + 1) * N + n, c);
            _mm256_storeu_ps(y + (size_t)(t + 2) * N + n, d);
            _mm256_storeu_ps(y + (size_t)(t + 3) * N + n, e);
        }
        const float *rows[4] = {x0, x1, x2, x3};
        for (; n < N; n++) {
            for (int r = 0; r < 4; r++) {
                float s = b ? b[n] : 0.0f;
                for (int k = 0; k < K; k++) {
                    s += rows[r][k] * wt[(size_t)k * N + n];
                }
                y[(size_t)(t + r) * N + n] = s;
            }
        }
    }
    for (; t < T; t++) {
        const float *xp = x + (size_t)t * K;
        float *yp = y + (size_t)t * N;
        for (int n = 0; n < N; n++) {
            float s = b ? b[n] : 0.0f;
            for (int k = 0; k < K; k++) {
                s += xp[k] * wt[(size_t)k * N + n];
            }
            yp[n] = s;
        }
    }
}

__attribute__((target("avx512f")))
static void linear_nn_avx512(const float *x, int T, int K, const float *wt, int N,
                             const float *b, float *y) {
    int t = 0;
    for (; t + 4 <= T; t += 4) {
        const float *x0 = x + (size_t)(t + 0) * K;
        const float *x1 = x + (size_t)(t + 1) * K;
        const float *x2 = x + (size_t)(t + 2) * K;
        const float *x3 = x + (size_t)(t + 3) * K;
        int n = 0;
        for (; n + 16 <= N; n += 16) {
            __m512 a = b ? _mm512_loadu_ps(b + n) : _mm512_setzero_ps();
            __m512 c = a, d = a, e = a;
            for (int k = 0; k < K; k++) {
                __m512 wv = _mm512_loadu_ps(wt + (size_t)k * N + n);
                a = _mm512_add_ps(a, _mm512_mul_ps(_mm512_set1_ps(x0[k]), wv));
                c = _mm512_add_ps(c, _mm512_mul_ps(_mm512_set1_ps(x1[k]), wv));
                d = _mm512_add_ps(d, _mm512_mul_ps(_mm512_set1_ps(x2[k]), wv));
                e = _mm512_add_ps(e, _mm512_mul_ps(_mm512_set1_ps(x3[k]), wv));
            }
            _mm512_storeu_ps(y + (size_t)(t + 0) * N + n, a);
            _mm512_storeu_ps(y + (size_t)(t + 1) * N + n, c);
            _mm512_storeu_ps(y + (size_t)(t + 2) * N + n, d);
            _mm512_storeu_ps(y + (size_t)(t + 3) * N + n, e);
        }
        const float *rows[4] = {x0, x1, x2, x3};
        for (; n < N; n++) {
            for (int r = 0; r < 4; r++) {
                float s = b ? b[n] : 0.0f;
                for (int k = 0; k < K; k++) {
                    s += rows[r][k] * wt[(size_t)k * N + n];
                }
                y[(size_t)(t + r) * N + n] = s;
            }
        }
    }
    for (; t < T; t++) {
        const float *xp = x + (size_t)t * K;
        float *yp = y + (size_t)t * N;
        for (int n = 0; n < N; n++) {
            float s = b ? b[n] : 0.0f;
            for (int k = 0; k < K; k++) {
                s += xp[k] * wt[(size_t)k * N + n];
            }
            yp[n] = s;
        }
    }
}
#endif

/* DEEPCW_SIMD=scalar|avx2|avx512 forces a path for testing/benchmarking. */
static void linear_nn(const float *x, int T, int K, const float *wt, int N,
                      const float *b, float *y) {
#ifdef DC_HAVE_X86_SIMD
    const char *isa = getenv("DEEPCW_SIMD");
    if (__builtin_cpu_supports("avx512f") &&
        (isa == NULL || strcmp(isa, "avx512") == 0)) {
        linear_nn_avx512(x, T, K, wt, N, b, y);
        return;
    }
    if (__builtin_cpu_supports("avx2") &&
        (isa == NULL || strcmp(isa, "avx2") == 0)) {
        linear_nn_avx2(x, T, K, wt, N, b, y);
        return;
    }
#endif
    linear_nn_c(x, T, K, wt, N, b, y);
}

static int simd_level(void) {
#ifdef DC_HAVE_X86_SIMD
    const char *isa = getenv("DEEPCW_SIMD");
    if (__builtin_cpu_supports("avx512f") &&
        (isa == NULL || strcmp(isa, "avx512") == 0)) {
        return 2;
    }
    if (__builtin_cpu_supports("avx2") &&
        (isa == NULL || strcmp(isa, "avx2") == 0)) {
        return 1;
    }
#endif
    return 0;
}

#ifdef DC_HAVE_X86_SIMD
__attribute__((target("avx2")))
static __m256 exp_avx2_ps(__m256 x) {
    x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f));
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.3762626647949f));
    __m256 fx = _mm256_floor_ps(
        _mm256_add_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                      _mm256_set1_ps(0.5f)));
    x = _mm256_sub_ps(x, _mm256_mul_ps(fx, _mm256_set1_ps(0.693359375f)));
    x = _mm256_sub_ps(x, _mm256_mul_ps(fx, _mm256_set1_ps(-2.12194440e-4f)));
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(5.0000001201E-1f));
    __m256 x2 = _mm256_mul_ps(x, x);
    y = _mm256_add_ps(_mm256_mul_ps(y, x2),
                      _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    __m256i e = _mm256_cvtps_epi32(fx);
    e = _mm256_add_epi32(e, _mm256_set1_epi32(0x7f));
    e = _mm256_slli_epi32(e, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

__attribute__((target("avx512f")))
static __m512 exp_avx512_ps(__m512 x) {
    x = _mm512_min_ps(x, _mm512_set1_ps(88.3762626647949f));
    x = _mm512_max_ps(x, _mm512_set1_ps(-88.3762626647949f));
    __m512 fx = _mm512_roundscale_ps(
        _mm512_add_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                      _mm512_set1_ps(0.5f)),
        _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    x = _mm512_sub_ps(x, _mm512_mul_ps(fx, _mm512_set1_ps(0.693359375f)));
    x = _mm512_sub_ps(x, _mm512_mul_ps(fx, _mm512_set1_ps(-2.12194440e-4f)));
    __m512 y = _mm512_set1_ps(1.9875691500E-4f);
    y = _mm512_add_ps(_mm512_mul_ps(y, x), _mm512_set1_ps(1.3981999507E-3f));
    y = _mm512_add_ps(_mm512_mul_ps(y, x), _mm512_set1_ps(8.3334519073E-3f));
    y = _mm512_add_ps(_mm512_mul_ps(y, x), _mm512_set1_ps(4.1665795894E-2f));
    y = _mm512_add_ps(_mm512_mul_ps(y, x), _mm512_set1_ps(1.6666665459E-1f));
    y = _mm512_add_ps(_mm512_mul_ps(y, x), _mm512_set1_ps(5.0000001201E-1f));
    __m512 x2 = _mm512_mul_ps(x, x);
    y = _mm512_add_ps(_mm512_mul_ps(y, x2),
                      _mm512_add_ps(x, _mm512_set1_ps(1.0f)));
    __m512i e = _mm512_cvtps_epi32(fx);
    e = _mm512_add_epi32(e, _mm512_set1_epi32(0x7f));
    e = _mm512_slli_epi32(e, 23);
    return _mm512_mul_ps(y, _mm512_castsi512_ps(e));
}
#endif

static float silu(float x) {
    return x / (1.0f + expf(-x));
}

static void silu_array_c(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        x[i] = silu(x[i]);
    }
}

#ifdef DC_HAVE_X86_SIMD
__attribute__((target("avx2")))
static void silu_array_avx2(float *x, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 e = exp_avx2_ps(_mm256_sub_ps(_mm256_setzero_ps(), v));
        _mm256_storeu_ps(x + i,
                         _mm256_div_ps(v, _mm256_add_ps(_mm256_set1_ps(1.0f), e)));
    }
    for (; i < n; i++) x[i] = silu(x[i]);
}

__attribute__((target("avx512f")))
static void silu_array_avx512(float *x, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        __m512 e = exp_avx512_ps(_mm512_sub_ps(_mm512_setzero_ps(), v));
        _mm512_storeu_ps(x + i,
                         _mm512_div_ps(v, _mm512_add_ps(_mm512_set1_ps(1.0f), e)));
    }
    for (; i < n; i++) x[i] = silu(x[i]);
}
#endif

static void silu_array(float *x, size_t n) {
    int sel = simd_level();
#ifdef DC_HAVE_X86_SIMD
    if (sel == 2) {
        silu_array_avx512(x, n);
        return;
    }
    if (sel == 1) {
        silu_array_avx2(x, n);
        return;
    }
#else
    (void)sel;
#endif
    silu_array_c(x, n);
}

static void glu_rows_c(const float *a, float *glu, int T, int C) {
    for (int t = 0; t < T; t++) {
        const float *arow = a + ((size_t)t * 2 * (size_t)C);
        const float *grow = arow + C;
        float *out = glu + (size_t)t * (size_t)C;
        for (int c = 0; c < C; c++) {
            out[c] = arow[c] / (1.0f + expf(-grow[c]));
        }
    }
}

#ifdef DC_HAVE_X86_SIMD
__attribute__((target("avx2")))
static void glu_rows_avx2(const float *a, float *glu, int T, int C) {
    for (int t = 0; t < T; t++) {
        const float *arow = a + ((size_t)t * 2 * (size_t)C);
        const float *grow = arow + C;
        float *out = glu + (size_t)t * (size_t)C;
        int c = 0;
        for (; c + 8 <= C; c += 8) {
            __m256 av = _mm256_loadu_ps(arow + c);
            __m256 gv = _mm256_loadu_ps(grow + c);
            __m256 e = exp_avx2_ps(_mm256_sub_ps(_mm256_setzero_ps(), gv));
            _mm256_storeu_ps(out + c,
                             _mm256_div_ps(av, _mm256_add_ps(_mm256_set1_ps(1.0f), e)));
        }
        for (; c < C; c++) out[c] = arow[c] / (1.0f + expf(-grow[c]));
    }
}

__attribute__((target("avx512f")))
static void glu_rows_avx512(const float *a, float *glu, int T, int C) {
    for (int t = 0; t < T; t++) {
        const float *arow = a + ((size_t)t * 2 * (size_t)C);
        const float *grow = arow + C;
        float *out = glu + (size_t)t * (size_t)C;
        int c = 0;
        for (; c + 16 <= C; c += 16) {
            __m512 av = _mm512_loadu_ps(arow + c);
            __m512 gv = _mm512_loadu_ps(grow + c);
            __m512 e = exp_avx512_ps(_mm512_sub_ps(_mm512_setzero_ps(), gv));
            _mm512_storeu_ps(out + c,
                             _mm512_div_ps(av, _mm512_add_ps(_mm512_set1_ps(1.0f), e)));
        }
        for (; c < C; c++) out[c] = arow[c] / (1.0f + expf(-grow[c]));
    }
}
#endif

static void glu_rows(const float *a, float *glu, int T, int C) {
    int sel = simd_level();
#ifdef DC_HAVE_X86_SIMD
    if (sel == 2) {
        glu_rows_avx512(a, glu, T, C);
        return;
    }
    if (sel == 1) {
        glu_rows_avx2(a, glu, T, C);
        return;
    }
#else
    (void)sel;
#endif
    glu_rows_c(a, glu, T, C);
}

static void ffn_forward(const float *x, float *out, int T, int C, int hidden,
                        const float *w1, const float *b1,
                        const float *w2, const float *b2, float *tmp) {
    linear_nt(x, T, C, w1, hidden, b1, tmp);
    silu_array(tmp, (size_t)T * (size_t)hidden);
    linear_nt(tmp, T, hidden, w2, C, b2, out);
}

static void attention_prep(float *qkv, float *kt, float *vt,
                           int T, int C, int heads, int hd, float scale) {
    for (int t = 0; t < T; t++) {
        float *qrow = qkv + (size_t)t * 3 * (size_t)C;
        for (int c = 0; c < C; c++) {
            qrow[c] *= scale;
        }
    }
    for (int h = 0; h < heads; h++) {
        for (int d = 0; d < hd; d++) {
            float *kdst = kt + ((size_t)h * (size_t)hd + (size_t)d) * (size_t)T;
            for (int t = 0; t < T; t++) {
                kdst[t] = qkv[(size_t)t * 3 * (size_t)C + (size_t)C +
                              (size_t)h * (size_t)hd + (size_t)d] * scale;
            }
        }
        for (int u = 0; u < T; u++) {
            float *vdst = vt + ((size_t)h * (size_t)T + (size_t)u) * (size_t)hd;
            const float *vsrc = qkv + (size_t)u * 3 * (size_t)C +
                                2 * (size_t)C + (size_t)h * (size_t)hd;
            for (int d = 0; d < hd; d++) {
                vdst[d] = vsrc[d];
            }
        }
    }
}

/* QK scores: qkv holds scaled Q, kt is scaled K in [h][d][T]. */
static void attention_qk_c(const float *qkv, const float *kt, float *scores,
                           int T, int C, int heads, int hd) {
    for (int h = 0; h < heads; h++) {
        int t = 0;
        for (; t + 4 <= T; t += 4) {
            const float *q0 = qkv + ((size_t)(t + 0) * 3 * (size_t)C +
                                     (size_t)h * (size_t)hd);
            const float *q1 = qkv + ((size_t)(t + 1) * 3 * (size_t)C +
                                     (size_t)h * (size_t)hd);
            const float *q2 = qkv + ((size_t)(t + 2) * 3 * (size_t)C +
                                     (size_t)h * (size_t)hd);
            const float *q3 = qkv + ((size_t)(t + 3) * 3 * (size_t)C +
                                     (size_t)h * (size_t)hd);
            int u = 0;
            for (; u + 4 <= T; u += 4) {
                float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                float e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                for (int d = 0; d < hd; d++) {
                    const float *kr = kt + ((size_t)h * (size_t)hd + (size_t)d) *
                                            (size_t)T + (size_t)u;
                    float k0 = kr[0], k1 = kr[1], k2 = kr[2], k3 = kr[3];
                    float q;
                    q = q0[d]; a0 += q * k0; a1 += q * k1; a2 += q * k2; a3 += q * k3;
                    q = q1[d]; b0 += q * k0; b1 += q * k1; b2 += q * k2; b3 += q * k3;
                    q = q2[d]; c0 += q * k0; c1 += q * k1; c2 += q * k2; c3 += q * k3;
                    q = q3[d]; e0 += q * k0; e1 += q * k1; e2 += q * k2; e3 += q * k3;
                }
                float *r;
                r = scores + ((size_t)h * (size_t)T + (size_t)(t + 0)) * (size_t)T + u;
                r[0] = a0; r[1] = a1; r[2] = a2; r[3] = a3;
                r = scores + ((size_t)h * (size_t)T + (size_t)(t + 1)) * (size_t)T + u;
                r[0] = b0; r[1] = b1; r[2] = b2; r[3] = b3;
                r = scores + ((size_t)h * (size_t)T + (size_t)(t + 2)) * (size_t)T + u;
                r[0] = c0; r[1] = c1; r[2] = c2; r[3] = c3;
                r = scores + ((size_t)h * (size_t)T + (size_t)(t + 3)) * (size_t)T + u;
                r[0] = e0; r[1] = e1; r[2] = e2; r[3] = e3;
            }
            for (; u < T; u++) {
                float a = 0, b = 0, c = 0, e = 0;
                for (int d = 0; d < hd; d++) {
                    float k = kt[((size_t)h * (size_t)hd + (size_t)d) * (size_t)T +
                                 (size_t)u];
                    a += q0[d] * k; b += q1[d] * k;
                    c += q2[d] * k; e += q3[d] * k;
                }
                scores[((size_t)h * (size_t)T + (size_t)(t + 0)) * (size_t)T + u] = a;
                scores[((size_t)h * (size_t)T + (size_t)(t + 1)) * (size_t)T + u] = b;
                scores[((size_t)h * (size_t)T + (size_t)(t + 2)) * (size_t)T + u] = c;
                scores[((size_t)h * (size_t)T + (size_t)(t + 3)) * (size_t)T + u] = e;
            }
        }
        for (; t < T; t++) {
            const float *q = qkv + (size_t)t * 3 * (size_t)C +
                             (size_t)h * (size_t)hd;
            float *row = scores + ((size_t)h * (size_t)T + (size_t)t) * (size_t)T;
            for (int u = 0; u < T; u++) {
                float a = 0;
                for (int d = 0; d < hd; d++) {
                    a += q[d] * kt[((size_t)h * (size_t)hd + (size_t)d) *
                                   (size_t)T + (size_t)u];
                }
                row[u] = a;
            }
        }
    }
}

static void attention_softmax_c(float *scores, int rows, int T) {
    for (int r = 0; r < rows; r++) {
        float *row = scores + (size_t)r * (size_t)T;
        float maxv = row[0];
        for (int u = 1; u < T; u++) {
            if (row[u] > maxv) maxv = row[u];
        }
        float sum = 0.0f;
        for (int u = 0; u < T; u++) {
            row[u] = expf(row[u] - maxv);
            sum += row[u];
        }
        float inv = 1.0f / sum;
        for (int u = 0; u < T; u++) row[u] *= inv;
    }
}

/* P*V accumulation: vt is V in [h][u][hd]. */
static void attention_pv_c(const float *vt, const float *scores, float *attn,
                           int T, int C, int heads, int hd) {
    for (int h = 0; h < heads; h++) {
        for (int t = 0; t < T; t++) {
            const float *restrict p = scores +
                ((size_t)h * (size_t)T + (size_t)t) * (size_t)T;
            const float *restrict vr = vt + (size_t)h * (size_t)T * (size_t)hd;
            float *restrict ap = attn + (size_t)t * (size_t)C + (size_t)h * (size_t)hd;
            for (int d = 0; d < hd; d++) ap[d] = 0.0f;
            for (int u = 0; u < T; u++) {
                float pu = p[u];
                const float *restrict vu = vr + (size_t)u * (size_t)hd;
                for (int d = 0; d < hd; d++) ap[d] += pu * vu[d];
            }
        }
    }
}

#ifdef DC_HAVE_X86_SIMD
__attribute__((target("avx2")))
static void attention_qk_avx2(const float *qkv, const float *kt, float *scores,
                              int T, int C, int heads, int hd) {
    for (int h = 0; h < heads; h++) {
        int t = 0;
        for (; t + 4 <= T; t += 4) {
            const float *q0 = qkv + ((size_t)(t + 0) * 3 * (size_t)C +
                                     (size_t)h * (size_t)hd);
            const float *q1 = qkv + ((size_t)(t + 1) * 3 * (size_t)C +
                                     (size_t)h * (size_t)hd);
            const float *q2 = qkv + ((size_t)(t + 2) * 3 * (size_t)C +
                                     (size_t)h * (size_t)hd);
            const float *q3 = qkv + ((size_t)(t + 3) * 3 * (size_t)C +
                                     (size_t)h * (size_t)hd);
            int u = 0;
            for (; u + 8 <= T; u += 8) {
                __m256 a = _mm256_setzero_ps(), b = a, c = a, e = a;
                for (int d = 0; d < hd; d++) {
                    __m256 kv = _mm256_loadu_ps(
                        kt + ((size_t)h * (size_t)hd + (size_t)d) * (size_t)T +
                        (size_t)u);
                    a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_broadcast_ss(q0 + d), kv));
                    b = _mm256_add_ps(b, _mm256_mul_ps(_mm256_broadcast_ss(q1 + d), kv));
                    c = _mm256_add_ps(c, _mm256_mul_ps(_mm256_broadcast_ss(q2 + d), kv));
                    e = _mm256_add_ps(e, _mm256_mul_ps(_mm256_broadcast_ss(q3 + d), kv));
                }
                _mm256_storeu_ps(scores + ((size_t)h * (size_t)T + (size_t)(t + 0)) *
                                 (size_t)T + u, a);
                _mm256_storeu_ps(scores + ((size_t)h * (size_t)T + (size_t)(t + 1)) *
                                 (size_t)T + u, b);
                _mm256_storeu_ps(scores + ((size_t)h * (size_t)T + (size_t)(t + 2)) *
                                 (size_t)T + u, c);
                _mm256_storeu_ps(scores + ((size_t)h * (size_t)T + (size_t)(t + 3)) *
                                 (size_t)T + u, e);
            }
            for (; u < T; u++) {
                float a = 0, b = 0, c = 0, e = 0;
                for (int d = 0; d < hd; d++) {
                    float k = kt[((size_t)h * (size_t)hd + (size_t)d) * (size_t)T +
                                 (size_t)u];
                    a += q0[d] * k; b += q1[d] * k;
                    c += q2[d] * k; e += q3[d] * k;
                }
                scores[((size_t)h * (size_t)T + (size_t)(t + 0)) * (size_t)T + u] = a;
                scores[((size_t)h * (size_t)T + (size_t)(t + 1)) * (size_t)T + u] = b;
                scores[((size_t)h * (size_t)T + (size_t)(t + 2)) * (size_t)T + u] = c;
                scores[((size_t)h * (size_t)T + (size_t)(t + 3)) * (size_t)T + u] = e;
            }
        }
        for (; t < T; t++) {
            const float *q = qkv + (size_t)t * 3 * (size_t)C +
                             (size_t)h * (size_t)hd;
            float *row = scores + ((size_t)h * (size_t)T + (size_t)t) * (size_t)T;
            int u = 0;
            for (; u + 8 <= T; u += 8) {
                __m256 a = _mm256_setzero_ps();
                for (int d = 0; d < hd; d++) {
                    __m256 kv = _mm256_loadu_ps(
                        kt + ((size_t)h * (size_t)hd + (size_t)d) * (size_t)T +
                        (size_t)u);
                    a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_broadcast_ss(q + d), kv));
                }
                _mm256_storeu_ps(row + u, a);
            }
            for (; u < T; u++) {
                float a = 0;
                for (int d = 0; d < hd; d++) {
                    a += q[d] * kt[((size_t)h * (size_t)hd + (size_t)d) *
                                   (size_t)T + (size_t)u];
                }
                row[u] = a;
            }
        }
    }
}

__attribute__((target("avx2")))
static float hmax256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_max_ps(lo, hi);
    __m128 sh = _mm_movehl_ps(lo, lo);
    lo = _mm_max_ps(lo, sh);
    sh = _mm_shuffle_ps(lo, lo, 1);
    lo = _mm_max_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

__attribute__((target("avx2")))
static void attention_softmax_avx2(float *scores, int rows, int T) {
    for (int r = 0; r < rows; r++) {
        float *row = scores + (size_t)r * (size_t)T;
        __m256 vmax = _mm256_set1_ps(-INFINITY);
        int u = 0;
        for (; u + 8 <= T; u += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row + u));
        }
        float maxv = hmax256(vmax);
        for (; u < T; u++) {
            if (row[u] > maxv) maxv = row[u];
        }
        __m256 maxb = _mm256_set1_ps(maxv);
        __m256 vsum = _mm256_setzero_ps();
        u = 0;
        for (; u + 8 <= T; u += 8) {
            __m256 e = exp_avx2_ps(_mm256_sub_ps(_mm256_loadu_ps(row + u), maxb));
            _mm256_storeu_ps(row + u, e);
            vsum = _mm256_add_ps(vsum, e);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, vsum);
        float sum = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) +
                    ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
        for (; u < T; u++) {
            row[u] = expf(row[u] - maxv);
            sum += row[u];
        }
        float inv = 1.0f / sum;
        __m256 vinv = _mm256_set1_ps(inv);
        u = 0;
        for (; u + 8 <= T; u += 8) {
            _mm256_storeu_ps(row + u, _mm256_mul_ps(_mm256_loadu_ps(row + u), vinv));
        }
        for (; u < T; u++) row[u] *= inv;
    }
}

__attribute__((target("avx2")))
static void attention_pv_avx2(const float *vt, const float *scores, float *attn,
                              int T, int C, int heads, int hd) {
    for (int h = 0; h < heads; h++) {
        const float *vr = vt + (size_t)h * (size_t)T * (size_t)hd;
        int t = 0;
        for (; t + 4 <= T; t += 4) {
            const float *p0 = scores + ((size_t)h * (size_t)T + (size_t)(t + 0)) *
                                       (size_t)T;
            const float *p1 = scores + ((size_t)h * (size_t)T + (size_t)(t + 1)) *
                                       (size_t)T;
            const float *p2 = scores + ((size_t)h * (size_t)T + (size_t)(t + 2)) *
                                       (size_t)T;
            const float *p3 = scores + ((size_t)h * (size_t)T + (size_t)(t + 3)) *
                                       (size_t)T;
            for (int db = 0; db < hd; db += 8) {
                __m256 a = _mm256_setzero_ps(), b = a, c = a, e = a;
                for (int u = 0; u < T; u++) {
                    __m256 v = _mm256_loadu_ps(vr + (size_t)u * (size_t)hd + (size_t)db);
                    a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_broadcast_ss(p0 + u), v));
                    b = _mm256_add_ps(b, _mm256_mul_ps(_mm256_broadcast_ss(p1 + u), v));
                    c = _mm256_add_ps(c, _mm256_mul_ps(_mm256_broadcast_ss(p2 + u), v));
                    e = _mm256_add_ps(e, _mm256_mul_ps(_mm256_broadcast_ss(p3 + u), v));
                }
                _mm256_storeu_ps(attn + (size_t)(t + 0) * (size_t)C +
                                 (size_t)h * (size_t)hd + (size_t)db, a);
                _mm256_storeu_ps(attn + (size_t)(t + 1) * (size_t)C +
                                 (size_t)h * (size_t)hd + (size_t)db, b);
                _mm256_storeu_ps(attn + (size_t)(t + 2) * (size_t)C +
                                 (size_t)h * (size_t)hd + (size_t)db, c);
                _mm256_storeu_ps(attn + (size_t)(t + 3) * (size_t)C +
                                 (size_t)h * (size_t)hd + (size_t)db, e);
            }
        }
        for (; t < T; t++) {
            const float *p = scores + ((size_t)h * (size_t)T + (size_t)t) * (size_t)T;
            for (int db = 0; db < hd; db += 8) {
                __m256 a = _mm256_setzero_ps();
                for (int u = 0; u < T; u++) {
                    __m256 v = _mm256_loadu_ps(vr + (size_t)u * (size_t)hd + (size_t)db);
                    a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_broadcast_ss(p + u), v));
                }
                _mm256_storeu_ps(attn + (size_t)t * (size_t)C +
                                 (size_t)h * (size_t)hd + (size_t)db, a);
            }
        }
    }
}

__attribute__((target("avx512f")))
static void attention_qk_avx512(const float *qkv, const float *kt, float *scores,
                                int T, int C, int heads, int hd) {
    for (int h = 0; h < heads; h++) {
        int t = 0;
        for (; t + 4 <= T; t += 4) {
            const float *q0 = qkv + ((size_t)(t + 0) * 3 * (size_t)C +
                                     (size_t)h * (size_t)hd);
            const float *q1 = qkv + ((size_t)(t + 1) * 3 * (size_t)C +
                                     (size_t)h * (size_t)hd);
            const float *q2 = qkv + ((size_t)(t + 2) * 3 * (size_t)C +
                                     (size_t)h * (size_t)hd);
            const float *q3 = qkv + ((size_t)(t + 3) * 3 * (size_t)C +
                                     (size_t)h * (size_t)hd);
            int u = 0;
            for (; u + 16 <= T; u += 16) {
                __m512 a = _mm512_setzero_ps(), b = a, c = a, e = a;
                for (int d = 0; d < hd; d++) {
                    __m512 kv = _mm512_loadu_ps(
                        kt + ((size_t)h * (size_t)hd + (size_t)d) * (size_t)T +
                        (size_t)u);
                    a = _mm512_add_ps(a, _mm512_mul_ps(_mm512_set1_ps(q0[d]), kv));
                    b = _mm512_add_ps(b, _mm512_mul_ps(_mm512_set1_ps(q1[d]), kv));
                    c = _mm512_add_ps(c, _mm512_mul_ps(_mm512_set1_ps(q2[d]), kv));
                    e = _mm512_add_ps(e, _mm512_mul_ps(_mm512_set1_ps(q3[d]), kv));
                }
                _mm512_storeu_ps(scores + ((size_t)h * (size_t)T + (size_t)(t + 0)) *
                                 (size_t)T + u, a);
                _mm512_storeu_ps(scores + ((size_t)h * (size_t)T + (size_t)(t + 1)) *
                                 (size_t)T + u, b);
                _mm512_storeu_ps(scores + ((size_t)h * (size_t)T + (size_t)(t + 2)) *
                                 (size_t)T + u, c);
                _mm512_storeu_ps(scores + ((size_t)h * (size_t)T + (size_t)(t + 3)) *
                                 (size_t)T + u, e);
            }
            for (; u < T; u++) {
                float a = 0, b = 0, c = 0, e = 0;
                for (int d = 0; d < hd; d++) {
                    float k = kt[((size_t)h * (size_t)hd + (size_t)d) * (size_t)T +
                                 (size_t)u];
                    a += q0[d] * k; b += q1[d] * k;
                    c += q2[d] * k; e += q3[d] * k;
                }
                scores[((size_t)h * (size_t)T + (size_t)(t + 0)) * (size_t)T + u] = a;
                scores[((size_t)h * (size_t)T + (size_t)(t + 1)) * (size_t)T + u] = b;
                scores[((size_t)h * (size_t)T + (size_t)(t + 2)) * (size_t)T + u] = c;
                scores[((size_t)h * (size_t)T + (size_t)(t + 3)) * (size_t)T + u] = e;
            }
        }
        for (; t < T; t++) {
            const float *q = qkv + (size_t)t * 3 * (size_t)C +
                             (size_t)h * (size_t)hd;
            float *row = scores + ((size_t)h * (size_t)T + (size_t)t) * (size_t)T;
            int u = 0;
            for (; u + 16 <= T; u += 16) {
                __m512 a = _mm512_setzero_ps();
                for (int d = 0; d < hd; d++) {
                    __m512 kv = _mm512_loadu_ps(
                        kt + ((size_t)h * (size_t)hd + (size_t)d) * (size_t)T +
                        (size_t)u);
                    a = _mm512_add_ps(a, _mm512_mul_ps(_mm512_set1_ps(q[d]), kv));
                }
                _mm512_storeu_ps(row + u, a);
            }
            for (; u < T; u++) {
                float a = 0;
                for (int d = 0; d < hd; d++) {
                    a += q[d] * kt[((size_t)h * (size_t)hd + (size_t)d) *
                                   (size_t)T + (size_t)u];
                }
                row[u] = a;
            }
        }
    }
}

__attribute__((target("avx512f")))
static void attention_softmax_avx512(float *scores, int rows, int T) {
    for (int r = 0; r < rows; r++) {
        float *row = scores + (size_t)r * (size_t)T;
        __m512 vmax = _mm512_set1_ps(-INFINITY);
        int u = 0;
        for (; u + 16 <= T; u += 16) {
            vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(row + u));
        }
        float maxv = _mm512_reduce_max_ps(vmax);
        for (; u < T; u++) {
            if (row[u] > maxv) maxv = row[u];
        }
        __m512 maxb = _mm512_set1_ps(maxv);
        __m512 vsum = _mm512_setzero_ps();
        u = 0;
        for (; u + 16 <= T; u += 16) {
            __m512 e = exp_avx512_ps(_mm512_sub_ps(_mm512_loadu_ps(row + u), maxb));
            _mm512_storeu_ps(row + u, e);
            vsum = _mm512_add_ps(vsum, e);
        }
        float sum = _mm512_reduce_add_ps(vsum);
        for (; u < T; u++) {
            row[u] = expf(row[u] - maxv);
            sum += row[u];
        }
        float inv = 1.0f / sum;
        __m512 vinv = _mm512_set1_ps(inv);
        u = 0;
        for (; u + 16 <= T; u += 16) {
            _mm512_storeu_ps(row + u, _mm512_mul_ps(_mm512_loadu_ps(row + u), vinv));
        }
        for (; u < T; u++) row[u] *= inv;
    }
}

__attribute__((target("avx512f")))
static void attention_pv_avx512(const float *vt, const float *scores, float *attn,
                                int T, int C, int heads, int hd) {
    for (int h = 0; h < heads; h++) {
        const float *vr = vt + (size_t)h * (size_t)T * (size_t)hd;
        int t = 0;
        for (; t + 4 <= T; t += 4) {
            const float *p0 = scores + ((size_t)h * (size_t)T + (size_t)(t + 0)) *
                                       (size_t)T;
            const float *p1 = scores + ((size_t)h * (size_t)T + (size_t)(t + 1)) *
                                       (size_t)T;
            const float *p2 = scores + ((size_t)h * (size_t)T + (size_t)(t + 2)) *
                                       (size_t)T;
            const float *p3 = scores + ((size_t)h * (size_t)T + (size_t)(t + 3)) *
                                       (size_t)T;
            for (int db = 0; db < hd; db += 16) {
                __m512 a = _mm512_setzero_ps(), b = a, c = a, e = a;
                for (int u = 0; u < T; u++) {
                    __m512 v = _mm512_loadu_ps(vr + (size_t)u * (size_t)hd + (size_t)db);
                    a = _mm512_add_ps(a, _mm512_mul_ps(_mm512_set1_ps(p0[u]), v));
                    b = _mm512_add_ps(b, _mm512_mul_ps(_mm512_set1_ps(p1[u]), v));
                    c = _mm512_add_ps(c, _mm512_mul_ps(_mm512_set1_ps(p2[u]), v));
                    e = _mm512_add_ps(e, _mm512_mul_ps(_mm512_set1_ps(p3[u]), v));
                }
                _mm512_storeu_ps(attn + (size_t)(t + 0) * (size_t)C +
                                 (size_t)h * (size_t)hd + (size_t)db, a);
                _mm512_storeu_ps(attn + (size_t)(t + 1) * (size_t)C +
                                 (size_t)h * (size_t)hd + (size_t)db, b);
                _mm512_storeu_ps(attn + (size_t)(t + 2) * (size_t)C +
                                 (size_t)h * (size_t)hd + (size_t)db, c);
                _mm512_storeu_ps(attn + (size_t)(t + 3) * (size_t)C +
                                 (size_t)h * (size_t)hd + (size_t)db, e);
            }
        }
        for (; t < T; t++) {
            const float *p = scores + ((size_t)h * (size_t)T + (size_t)t) * (size_t)T;
            for (int db = 0; db < hd; db += 16) {
                __m512 a = _mm512_setzero_ps();
                for (int u = 0; u < T; u++) {
                    __m512 v = _mm512_loadu_ps(vr + (size_t)u * (size_t)hd + (size_t)db);
                    a = _mm512_add_ps(a, _mm512_mul_ps(_mm512_set1_ps(p[u]), v));
                }
                _mm512_storeu_ps(attn + (size_t)t * (size_t)C +
                                 (size_t)h * (size_t)hd + (size_t)db, a);
            }
        }
    }
}
#endif

static void attention_forward(const DcModel *m, const DcBlock *b,
                              const float *x, float *out, int T,
                              float *qkv, float *kt, float *vt,
                              float *scores, float *attn) {
    int C = m->hidden;
    int heads = m->heads;
    int hd = m->head_dim;
    linear_nt(x, T, C, b->in_proj_w, 3 * C, b->in_proj_b, qkv);
    float scale = powf((float)hd, -0.25f);
    attention_prep(qkv, kt, vt, T, C, heads, hd, scale);
    int sel = 0;
#ifdef DC_HAVE_X86_SIMD
    const char *isa = getenv("DEEPCW_SIMD");
    if (__builtin_cpu_supports("avx512f") &&
        (isa == NULL || strcmp(isa, "avx512") == 0)) {
        sel = 2;
    } else if (__builtin_cpu_supports("avx2") &&
               (isa == NULL || strcmp(isa, "avx2") == 0)) {
        sel = 1;
    }
#endif
    if (sel == 2) {
#ifdef DC_HAVE_X86_SIMD
        attention_qk_avx512(qkv, kt, scores, T, C, heads, hd);
        attention_softmax_avx512(scores, heads * T, T);
        if (hd % 16 == 0) {
            attention_pv_avx512(vt, scores, attn, T, C, heads, hd);
        } else {
            attention_pv_c(vt, scores, attn, T, C, heads, hd);
        }
#endif
    } else if (sel == 1) {
#ifdef DC_HAVE_X86_SIMD
        attention_qk_avx2(qkv, kt, scores, T, C, heads, hd);
        attention_softmax_avx2(scores, heads * T, T);
        if (hd % 8 == 0) {
            attention_pv_avx2(vt, scores, attn, T, C, heads, hd);
        } else {
            attention_pv_c(vt, scores, attn, T, C, heads, hd);
        }
#endif
    } else {
        attention_qk_c(qkv, kt, scores, T, C, heads, hd);
        attention_softmax_c(scores, heads * T, T);
        attention_pv_c(vt, scores, attn, T, C, heads, hd);
    }
    linear_nn(attn, T, C, b->out_proj_wt, C, b->out_proj_b, out);
}

static void conv_module_forward(const DcModel *m, const DcBlock *b,
                                const float *x, float *out, int T,
                                float *pw1, float *glu, float *dw) {
    int C = m->hidden;
    linear_nn(x, T, C, b->pw1_wt, 2 * C, b->pw1_b, pw1);
    glu_rows(pw1, glu, T, C);
    int K = b->dw_kernel;
    int pad = K / 2;
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < C; c++) {
            float sum = b->dw_b[c];
            for (int k = 0; k < K; k++) {
                int ti = t + k - pad;
                if (ti < 0 || ti >= T) continue;
                sum += b->dw_w[(size_t)c * K + (size_t)k] * glu[(size_t)ti * C + c];
            }
            dw[(size_t)t * C + c] = sum;
        }
    }
    silu_array(dw, (size_t)T * (size_t)C);
    linear_nn(dw, T, C, b->pw2_wt, C, b->pw2_b, out);
}

float *dc_model_forward(const DcModel *model, const float *spec,
                        int T_in, int F_in, int *T_out,
                        char *err, size_t err_len) {
    if (F_in != model->input_bins) {
        dc_set_error(err, err_len, "spectrogram has %d bins, model expects %d",
                     F_in, model->input_bins);
        return NULL;
    }
    if (T_in <= 0) {
        dc_set_error(err, err_len, "empty spectrogram");
        return NULL;
    }

    int H = T_in;
    int W = F_in;
    int in_c = 1;
    float *x = (float *)dc_malloc((size_t)H * (size_t)W * sizeof(float), err, err_len);
    if (x == NULL) return NULL;
    memcpy(x, spec, (size_t)H * (size_t)W * sizeof(float));
    for (int s = 0; s < model->n_frontend; s++) {
        const DcFrontendStage *st = &model->frontend[s];
        int Ho = (H + 2 * st->ph - st->kh) / st->sh + 1;
        int Wo = (W + 2 * st->pw - st->kw) / st->sw + 1;
        if (Ho <= 0 || Wo <= 0) {
            dc_set_error(err, err_len, "audio is too short for the model frontend");
            free(x);
            return NULL;
        }
        float *xq = (float *)dc_malloc((size_t)in_c * (size_t)H * (size_t)W * sizeof(float),
                                       err, err_len);
        float *y = (float *)dc_malloc((size_t)st->out_channels * (size_t)Ho *
                                      (size_t)Wo * sizeof(float), err, err_len);
        if (xq == NULL || y == NULL) {
            free(xq);
            free(y);
            free(x);
            return NULL;
        }
        quantize_input(x, (size_t)in_c * (size_t)H * (size_t)W, st->input_scale,
                       st->input_zero_point, xq);
        if (conv2d(xq, in_c, H, W, st, y, Ho, Wo, err, err_len) != 0) {
            free(xq);
            free(y);
            free(x);
            return NULL;
        }
        groupnorm_relu(y, st->out_channels, Ho, Wo, st->groups,
                       st->affine_w, st->affine_b);
        free(xq);
        free(x);
        x = y;
        H = Ho;
        W = Wo;
        in_c = st->out_channels;
    }

    int C = model->hidden;
    int flat = model->flat;
    if (in_c * W != flat) {
        dc_set_error(err, err_len, "frontend produced %d values, expected %d",
                     in_c * W, flat);
        free(x);
        return NULL;
    }
    float *flatx = (float *)dc_malloc((size_t)H * (size_t)flat * sizeof(float),
                                      err, err_len);
    if (flatx == NULL) {
        free(x);
        return NULL;
    }
    for (int t = 0; t < H; t++) {
        for (int c = 0; c < in_c; c++) {
            for (int w = 0; w < W; w++) {
                flatx[(size_t)t * flat + (size_t)c * W + (size_t)w] =
                    x[((size_t)c * H + (size_t)t) * W + (size_t)w];
            }
        }
    }
    free(x);

    float *h = (float *)dc_malloc((size_t)H * (size_t)C * sizeof(float), err, err_len);
    float *norm = (float *)dc_malloc((size_t)H * (size_t)C * sizeof(float), err, err_len);
    float *ffn_tmp = (float *)dc_malloc((size_t)H * (size_t)model->ffn_hidden * sizeof(float),
                                        err, err_len);
    float *res = (float *)dc_malloc((size_t)H * (size_t)C * sizeof(float), err, err_len);
    float *out = (float *)dc_malloc((size_t)H * (size_t)C * sizeof(float), err, err_len);
    float *qkv = (float *)dc_malloc((size_t)H * 3 * (size_t)C * sizeof(float), err, err_len);
    float *kt = (float *)dc_malloc((size_t)H * (size_t)C * sizeof(float), err, err_len);
    float *vt = (float *)dc_malloc((size_t)H * (size_t)C * sizeof(float), err, err_len);
    float *scores = (float *)dc_malloc((size_t)model->heads * (size_t)H * (size_t)H *
                                       sizeof(float), err, err_len);
    float *attn = (float *)dc_malloc((size_t)H * (size_t)C * sizeof(float), err, err_len);
    float *pw1 = (float *)dc_malloc((size_t)H * 2 * (size_t)C * sizeof(float), err, err_len);
    float *glu = (float *)dc_malloc((size_t)H * (size_t)C * sizeof(float), err, err_len);
    float *dw = (float *)dc_malloc((size_t)H * (size_t)C * sizeof(float), err, err_len);
    if (h == NULL || norm == NULL || ffn_tmp == NULL || res == NULL || out == NULL ||
        qkv == NULL || kt == NULL || vt == NULL || scores == NULL || attn == NULL ||
        pw1 == NULL || glu == NULL || dw == NULL) {
        free(flatx); free(h); free(norm); free(ffn_tmp); free(res); free(out);
        free(qkv); free(kt); free(vt); free(scores); free(attn);
        free(pw1); free(glu); free(dw);
        return NULL;
    }

    linear_nt(flatx, H, flat, model->input_proj_w, C, model->input_proj_b, h);
    free(flatx);
    layernorm_rows(h, norm, H, C, model->input_norm_w, model->input_norm_b, 1e-6f);
    memcpy(h, norm, (size_t)H * C * sizeof(float));
    for (int t = 0; t < H; t++) {
        for (int c = 0; c < C; c++) {
            double angle = (double)t * (double)model->posenc_exp[c / 2];
            float v = (c & 1) ? (float)cos(angle) : (float)sin(angle);
            h[(size_t)t * C + c] += v;
        }
    }

    const char *dump_blocks = getenv("DEEPCW_DUMP_BLOCKS");
    for (int bi = 0; bi < model->blocks; bi++) {
        const DcBlock *b = &model->block_data[bi];
        memcpy(res, h, (size_t)H * C * sizeof(float));
        layernorm_rows(h, norm, H, C, b->ffn1_norm_w, b->ffn1_norm_b, 1e-6f);
        ffn_forward(norm, out, H, C, model->ffn_hidden,
                    b->ffn1_w1, b->ffn1_b1, b->ffn1_w2, b->ffn1_b2, ffn_tmp);
        for (size_t i = 0; i < (size_t)H * C; i++) {
            h[i] = res[i] + 0.5f * out[i];
        }

        memcpy(res, h, (size_t)H * C * sizeof(float));
        layernorm_rows(h, norm, H, C, b->attn_norm_w, b->attn_norm_b, 1e-6f);
        attention_forward(model, b, norm, out, H, qkv, kt, vt, scores, attn);
        for (size_t i = 0; i < (size_t)H * C; i++) {
            h[i] = res[i] + out[i];
        }

        memcpy(res, h, (size_t)H * C * sizeof(float));
        layernorm_rows(h, norm, H, C, b->conv_norm_w, b->conv_norm_b, 1e-6f);
        conv_module_forward(model, b, norm, out, H, pw1, glu, dw);
        for (size_t i = 0; i < (size_t)H * C; i++) {
            h[i] = res[i] + out[i];
        }

        memcpy(res, h, (size_t)H * C * sizeof(float));
        layernorm_rows(h, norm, H, C, b->ffn2_norm_w, b->ffn2_norm_b, 1e-6f);
        ffn_forward(norm, out, H, C, model->ffn_hidden,
                    b->ffn2_w1, b->ffn2_b1, b->ffn2_w2, b->ffn2_b2, ffn_tmp);
        for (size_t i = 0; i < (size_t)H * C; i++) {
            h[i] = res[i] + 0.5f * out[i];
        }

        layernorm_rows(h, norm, H, C, b->final_norm_w, b->final_norm_b, 1e-6f);
        memcpy(h, norm, (size_t)H * C * sizeof(float));
        if (dump_blocks != NULL) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/block_%02d.bin", dump_blocks, bi);
            FILE *df = fopen(path, "wb");
            if (df != NULL) {
                fwrite(h, sizeof(float), (size_t)H * C, df);
                fclose(df);
            }
        }
    }

    layernorm_rows(h, norm, H, C, model->out_norm_w, model->out_norm_b, 1e-6f);
    float *logits = (float *)dc_malloc((size_t)H * (size_t)model->classes * sizeof(float),
                                       err, err_len);
    if (logits != NULL) {
        linear_nt(norm, H, C, model->cls_w, model->classes, model->cls_b, logits);
        if (dump_blocks != NULL) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/logits.bin", dump_blocks);
            FILE *df = fopen(path, "wb");
            if (df != NULL) {
                fwrite(logits, sizeof(float), (size_t)H * (size_t)model->classes, df);
                fclose(df);
            }
        }
    }

    free(h); free(norm); free(ffn_tmp); free(res); free(out);
    free(qkv); free(kt); free(vt); free(scores); free(attn);
    free(pw1); free(glu); free(dw);
    if (T_out != NULL) *T_out = H;
    return logits;
}
