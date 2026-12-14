#ifndef DC_ONNX_H
#define DC_ONNX_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    char *name;
    int type; /* 1 float, 2 int, 3 string, 4 floats, 5 ints */
    float f;
    int64_t i;
    char *s;
    float *floats;
    int n_floats;
    int64_t *ints;
    int n_ints;
} DcOnnxAttr;

typedef struct {
    char *name;
    char *op_type;
    char **inputs;
    int n_inputs;
    char **outputs;
    int n_outputs;
    DcOnnxAttr *attrs;
    int n_attrs;
} DcOnnxNode;

typedef struct {
    char *name;
    int data_type; /* ONNX TensorProto.DataType */
    int64_t *dims;
    int rank;
    size_t count;
    void *data;
} DcOnnxTensor;

typedef struct {
    DcOnnxNode *nodes;
    int n_nodes;
    DcOnnxTensor *inits;
    int n_inits;
} DcOnnxModel;

/* ONNX TensorProto data types used by these models. */
enum {
    DC_ONNX_FLOAT = 1,
    DC_ONNX_UINT8 = 2,
    DC_ONNX_INT8 = 3,
    DC_ONNX_INT32 = 6,
    DC_ONNX_INT64 = 7
};

int dc_onnx_load(const char *path, DcOnnxModel *model,
                 char *err, size_t err_len);
void dc_onnx_free(DcOnnxModel *model);

const DcOnnxTensor *dc_onnx_find_init(const DcOnnxModel *model, const char *name);
const DcOnnxNode *dc_onnx_find_node_output(const DcOnnxModel *model,
                                           const char *output);
const DcOnnxNode *dc_onnx_find_node_input(const DcOnnxModel *model,
                                          const char *input);
const DcOnnxAttr *dc_onnx_node_attr(const DcOnnxNode *node, const char *name);
int64_t dc_onnx_attr_int(const DcOnnxNode *node, const char *name, int64_t def);
const int64_t *dc_onnx_attr_ints(const DcOnnxNode *node, const char *name,
                                 int *count);
const char *dc_onnx_attr_str(const DcOnnxNode *node, const char *name);

#endif
