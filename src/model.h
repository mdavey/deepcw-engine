#ifndef DC_MODEL_H
#define DC_MODEL_H

#include "json.h"
#include "onnx.h"

#include <stdio.h>

typedef struct {
    int out_channels;
    int in_channels;
    int kh;
    int kw;
    int sh;
    int sw;
    int ph;
    int pw;
    int groups;
    float input_scale;
    uint8_t input_zero_point;
    float *weight;      /* [out_channels][in_channels][kh][kw], dequantized */
    float *weight_t;    /* [kh][kw][in_channels][out_channels] for SIMD conv */
    const float *affine_w; /* [out_channels][1][1] */
    const float *affine_b;
} DcFrontendStage;

typedef struct {
    const float *ffn1_norm_w;
    const float *ffn1_norm_b;
    const float *ffn1_w1;
    const float *ffn1_b1;
    const float *ffn1_w2;
    const float *ffn1_b2;

    const float *attn_norm_w;
    const float *attn_norm_b;
    const float *in_proj_w;
    const float *in_proj_b;
    const float *out_proj_w;
    float *out_proj_wt; /* [hidden][hidden], transposed for linear_nn */
    const float *out_proj_b;

    const float *conv_norm_w;
    const float *conv_norm_b;
    const float *pw1_w;
    float *pw1_wt; /* [hidden][2*hidden], transposed for linear_nn */
    const float *pw1_b;
    const float *dw_w;
    const float *dw_b;
    int dw_kernel;
    const float *pw2_w;
    float *pw2_wt; /* [hidden][hidden], transposed for linear_nn */
    const float *pw2_b;

    const float *ffn2_norm_w;
    const float *ffn2_norm_b;
    const float *ffn2_w1;
    const float *ffn2_b1;
    const float *ffn2_w2;
    const float *ffn2_b2;

    const float *final_norm_w;
    const float *final_norm_b;
} DcBlock;

typedef struct {
    DcMetadata meta;
    DcOnnxModel onnx;

    int hidden;      /* C */
    int input_bins;  /* frequency bins fed to the frontend */
    int flat;        /* flattened frontend output size */
    int blocks;
    int heads;
    int head_dim;
    int ffn_hidden;
    int classes;
    int blank_index;
    int space_index;
    int n_chars;
    char chars[64];

    int n_frontend;
    DcFrontendStage frontend[8];

    const float *input_proj_w; /* [flat][hidden] */
    const float *input_proj_b; /* [hidden] */
    const float *input_norm_w;
    const float *input_norm_b;
    const float *posenc_exp; /* [hidden/2] */

    DcBlock *block_data;

    const float *out_norm_w;
    const float *out_norm_b;
    const float *cls_w; /* [hidden][classes] */
    const float *cls_b; /* [classes] */
} DcModel;

int dc_model_load(const char *onnx_path, const DcMetadata *meta,
                  DcModel *model, char *err, size_t err_len);
void dc_model_free(DcModel *model);

/* Print an architecture summary and weight checksums. */
void dc_model_info(const DcModel *model, FILE *out);

/*
 * Run the encoder. spec is [T_in][input_bins] row-major. Returns a malloc'd
 * [T_out][classes] logits array (not log-softmax) and sets *T_out.
 */
float *dc_model_forward(const DcModel *model, const float *spec,
                        int T_in, int F_in, int *T_out,
                        char *err, size_t err_len);

#endif
