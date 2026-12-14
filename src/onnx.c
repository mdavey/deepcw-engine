#include "onnx.h"
#include "util.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
    char *err;
    size_t err_len;
} Reader;

typedef struct {
    int64_t *v;
    int n;
    int cap;
} Int64Vec;

typedef struct {
    char **v;
    int n;
    int cap;
} StrVec;

typedef struct {
    DcOnnxAttr *v;
    int n;
    int cap;
} AttrVec;

static int parse_error(Reader *r, const char *msg) {
    dc_set_error(r->err, r->err_len, "ONNX error: %s", msg);
    return -1;
}

static int read_varint(Reader *r, uint64_t *out) {
    uint64_t value = 0;
    int shift = 0;
    while (r->p < r->end) {
        uint8_t byte = *r->p++;
        if (shift >= 64) {
            return parse_error(r, "varint overflow");
        }
        value |= (uint64_t)(byte & 0x7Fu) << shift;
        if ((byte & 0x80u) == 0) {
            *out = value;
            return 0;
        }
        shift += 7;
    }
    return parse_error(r, "truncated varint");
}

static int read_tag(Reader *r, uint32_t *field, int *wire) {
    uint64_t tag = 0;
    if (read_varint(r, &tag) != 0) {
        return -1;
    }
    *field = (uint32_t)(tag >> 3);
    *wire = (int)(tag & 7u);
    return 0;
}

static int read_slice(Reader *r, const uint8_t **data, size_t *len) {
    uint64_t n = 0;
    if (read_varint(r, &n) != 0) {
        return -1;
    }
    if (n > (uint64_t)(r->end - r->p)) {
        return parse_error(r, "length-delimited field exceeds buffer");
    }
    *data = r->p;
    *len = (size_t)n;
    r->p += n;
    return 0;
}

static int skip_wire(Reader *r, int wire) {
    switch (wire) {
        case 0: {
            uint64_t ignored = 0;
            return read_varint(r, &ignored);
        }
        case 1:
            if (r->end - r->p < 8) return parse_error(r, "truncated fixed64");
            r->p += 8;
            return 0;
        case 2: {
            const uint8_t *data = NULL;
            size_t len = 0;
            return read_slice(r, &data, &len);
        }
        case 5:
            if (r->end - r->p < 4) return parse_error(r, "truncated fixed32");
            r->p += 4;
            return 0;
        default:
            return parse_error(r, "unsupported protobuf wire type");
    }
}

static char *read_string_copy(Reader *r) {
    const uint8_t *data = NULL;
    size_t len = 0;
    if (read_slice(r, &data, &len) != 0) {
        return NULL;
    }
    char *s = (char *)dc_malloc(len + 1, r->err, r->err_len);
    if (s == NULL) {
        return NULL;
    }
    memcpy(s, data, len);
    s[len] = '\0';
    return s;
}

static int int64_push(Reader *r, Int64Vec *v, int64_t value) {
    if (v->n == v->cap) {
        int cap = v->cap ? v->cap * 2 : 8;
        int64_t *p = (int64_t *)dc_realloc(v->v, (size_t)cap * sizeof(int64_t),
                                           r->err, r->err_len);
        if (p == NULL) {
            return -1;
        }
        v->v = p;
        v->cap = cap;
    }
    v->v[v->n++] = value;
    return 0;
}

static int str_push(Reader *r, StrVec *v, char *s) {
    if (v->n == v->cap) {
        int cap = v->cap ? v->cap * 2 : 8;
        char **p = (char **)dc_realloc(v->v, (size_t)cap * sizeof(char *),
                                       r->err, r->err_len);
        if (p == NULL) {
            return -1;
        }
        v->v = p;
        v->cap = cap;
    }
    v->v[v->n++] = s;
    return 0;
}

static void strvec_free(StrVec *v) {
    for (int i = 0; i < v->n; i++) {
        free(v->v[i]);
    }
    free(v->v);
    memset(v, 0, sizeof(*v));
}

static void int64vec_free(Int64Vec *v) {
    free(v->v);
    memset(v, 0, sizeof(*v));
}

static int parse_attr(Reader *r, DcOnnxAttr *attr);

static int attr_push(Reader *r, AttrVec *v, DcOnnxAttr attr) {
    if (v->n == v->cap) {
        int cap = v->cap ? v->cap * 2 : 8;
        DcOnnxAttr *p = (DcOnnxAttr *)dc_realloc(v->v, (size_t)cap * sizeof(DcOnnxAttr),
                                                  r->err, r->err_len);
        if (p == NULL) {
            return -1;
        }
        v->v = p;
        v->cap = cap;
    }
    v->v[v->n++] = attr;
    return 0;
}

static void attr_free(DcOnnxAttr *a) {
    free(a->name);
    free(a->s);
    free(a->floats);
    free(a->ints);
    memset(a, 0, sizeof(*a));
}

static int parse_attr(Reader *r, DcOnnxAttr *attr) {
    memset(attr, 0, sizeof(*attr));
    Int64Vec ints = {0};
    float *floats = NULL;
    int n_floats = 0;
    int cap_floats = 0;
    int rc = -1;

    while (r->p < r->end) {
        uint32_t field = 0;
        int wire = 0;
        if (read_tag(r, &field, &wire) != 0) {
            goto done;
        }
        switch (field) {
            case 1: { /* name */
                free(attr->name);
                attr->name = read_string_copy(r);
                if (attr->name == NULL) goto done;
                break;
            }
            case 2: { /* f: float */
                if (wire != 5 || r->end - r->p < 4) {
                    parse_error(r, "invalid float attribute");
                    goto done;
                }
                float value;
                memcpy(&value, r->p, 4);
                r->p += 4;
                attr->f = value;
                attr->type = 1;
                break;
            }
            case 3: { /* i: int */
                uint64_t value = 0;
                if (read_varint(r, &value) != 0) goto done;
                attr->i = (int64_t)value;
                attr->type = 2;
                break;
            }
            case 4: { /* s: string */
                free(attr->s);
                attr->s = read_string_copy(r);
                if (attr->s == NULL) goto done;
                attr->type = 3;
                break;
            }
            case 5: { /* t: tensor; not needed */
                if (skip_wire(r, wire) != 0) goto done;
                break;
            }
            case 7: { /* floats */
                if (wire == 2) {
                    const uint8_t *data = NULL;
                    size_t len = 0;
                    if (read_slice(r, &data, &len) != 0) goto done;
                    if (len % 4 != 0) {
                        parse_error(r, "packed float attribute has bad length");
                        goto done;
                    }
                    int count = (int)(len / 4);
                    int need = n_floats + count;
                    if (need > cap_floats) {
                        int cap = cap_floats ? cap_floats : 8;
                        while (cap < need) cap *= 2;
                        float *p = (float *)dc_realloc(floats, (size_t)cap * sizeof(float),
                                                       r->err, r->err_len);
                        if (p == NULL) goto done;
                        floats = p;
                        cap_floats = cap;
                    }
                    for (int i = 0; i < count; i++) {
                        memcpy(&floats[n_floats++], data + i * 4, 4);
                    }
                } else if (wire == 5) {
                    if (r->end - r->p < 4) {
                        parse_error(r, "truncated float attribute");
                        goto done;
                    }
                    int need = n_floats + 1;
                    if (need > cap_floats) {
                        int cap = cap_floats ? cap_floats * 2 : 8;
                        float *p = (float *)dc_realloc(floats, (size_t)cap * sizeof(float),
                                                       r->err, r->err_len);
                        if (p == NULL) goto done;
                        floats = p;
                        cap_floats = cap;
                    }
                    memcpy(&floats[n_floats++], r->p, 4);
                    r->p += 4;
                } else {
                    parse_error(r, "invalid floats attribute wire type");
                    goto done;
                }
                attr->type = 4;
                break;
            }
            case 8: { /* ints */
                if (wire == 2) {
                    const uint8_t *data = NULL;
                    size_t len = 0;
                    if (read_slice(r, &data, &len) != 0) goto done;
                    Reader sub = {data, data + len, r->err, r->err_len};
                    while (sub.p < sub.end) {
                        uint64_t value = 0;
                        if (read_varint(&sub, &value) != 0) goto done;
                        if (int64_push(r, &ints, (int64_t)value) != 0) goto done;
                    }
                } else if (wire == 0) {
                    uint64_t value = 0;
                    if (read_varint(r, &value) != 0) goto done;
                    if (int64_push(r, &ints, (int64_t)value) != 0) goto done;
                } else {
                    parse_error(r, "invalid ints attribute wire type");
                    goto done;
                }
                attr->type = 5;
                break;
            }
            default:
                if (skip_wire(r, wire) != 0) goto done;
                break;
        }
    }

    if (n_floats > 0) {
        attr->floats = floats;
        attr->n_floats = n_floats;
        floats = NULL;
    }
    if (ints.n > 0) {
        attr->ints = ints.v;
        attr->n_ints = ints.n;
        ints.v = NULL;
    }
    rc = 0;

done:
    free(floats);
    int64vec_free(&ints);
    if (rc != 0) {
        attr_free(attr);
    }
    return rc;
}

static int parse_attr_submessage(Reader *r, DcOnnxAttr *attr) {
    const uint8_t *data = NULL;
    size_t len = 0;
    if (read_slice(r, &data, &len) != 0) {
        return -1;
    }
    Reader sub = {data, data + len, r->err, r->err_len};
    return parse_attr(&sub, attr);
}

static int parse_node(Reader *r, DcOnnxNode *node) {
    memset(node, 0, sizeof(*node));
    StrVec inputs = {0};
    StrVec outputs = {0};
    AttrVec attrs = {0};
    int rc = -1;

    while (r->p < r->end) {
        uint32_t field = 0;
        int wire = 0;
        if (read_tag(r, &field, &wire) != 0) goto done;
        switch (field) {
            case 1: { /* input */
                char *s = read_string_copy(r);
                if (s == NULL) goto done;
                if (str_push(r, &inputs, s) != 0) {
                    free(s);
                    goto done;
                }
                break;
            }
            case 2: { /* output */
                char *s = read_string_copy(r);
                if (s == NULL) goto done;
                if (str_push(r, &outputs, s) != 0) {
                    free(s);
                    goto done;
                }
                break;
            }
            case 3: { /* name */
                free(node->name);
                node->name = read_string_copy(r);
                if (node->name == NULL) goto done;
                break;
            }
            case 4: { /* op_type */
                free(node->op_type);
                node->op_type = read_string_copy(r);
                if (node->op_type == NULL) goto done;
                break;
            }
            case 5: { /* attribute */
                DcOnnxAttr attr;
                if (parse_attr_submessage(r, &attr) != 0) goto done;
                if (attr_push(r, &attrs, attr) != 0) {
                    attr_free(&attr);
                    goto done;
                }
                break;
            }
            default:
                if (skip_wire(r, wire) != 0) goto done;
                break;
        }
    }

    node->inputs = inputs.v;
    node->n_inputs = inputs.n;
    inputs.v = NULL;
    inputs.n = 0;
    node->outputs = outputs.v;
    node->n_outputs = outputs.n;
    outputs.v = NULL;
    outputs.n = 0;
    node->attrs = attrs.v;
    node->n_attrs = attrs.n;
    attrs.v = NULL;
    attrs.n = 0;
    rc = 0;

done:
    strvec_free(&inputs);
    strvec_free(&outputs);
    for (int i = 0; i < attrs.n; i++) {
        attr_free(&attrs.v[i]);
    }
    free(attrs.v);
    if (rc != 0) {
        free(node->name);
        free(node->op_type);
        for (int i = 0; i < node->n_inputs; i++) free(node->inputs[i]);
        free(node->inputs);
        for (int i = 0; i < node->n_outputs; i++) free(node->outputs[i]);
        free(node->outputs);
        for (int i = 0; i < node->n_attrs; i++) attr_free(&node->attrs[i]);
        free(node->attrs);
        memset(node, 0, sizeof(*node));
    }
    return rc;
}

static int node_push(Reader *r, DcOnnxModel *model, DcOnnxNode *node) {
    DcOnnxNode *p = (DcOnnxNode *)dc_realloc(
        model->nodes, (size_t)(model->n_nodes + 1) * sizeof(DcOnnxNode),
        r->err, r->err_len);
    if (p == NULL) {
        return -1;
    }
    model->nodes = p;
    model->nodes[model->n_nodes++] = *node;
    memset(node, 0, sizeof(*node));
    return 0;
}

static int parse_node_submessage(Reader *r, DcOnnxModel *model) {
    const uint8_t *data = NULL;
    size_t len = 0;
    if (read_slice(r, &data, &len) != 0) {
        return -1;
    }
    Reader sub = {data, data + len, r->err, r->err_len};
    DcOnnxNode node;
    if (parse_node(&sub, &node) != 0) {
        return -1;
    }
    if (node_push(r, model, &node) != 0) {
        free(node.name);
        free(node.op_type);
        for (int i = 0; i < node.n_inputs; i++) free(node.inputs[i]);
        free(node.inputs);
        for (int i = 0; i < node.n_outputs; i++) free(node.outputs[i]);
        free(node.outputs);
        for (int i = 0; i < node.n_attrs; i++) attr_free(&node.attrs[i]);
        free(node.attrs);
        return -1;
    }
    return 0;
}

static int parse_tensor(Reader *r, DcOnnxTensor *tensor) {
    memset(tensor, 0, sizeof(*tensor));
    Int64Vec dims = {0};
    const uint8_t *raw = NULL;
    size_t raw_len = 0;
    float *float_data = NULL;
    int n_float_data = 0;
    int cap_float_data = 0;
    int32_t *int32_data = NULL;
    int n_int32_data = 0;
    int cap_int32_data = 0;
    Int64Vec int64_data = {0};
    int data_type = 0;
    int external = 0;
    int data_location = 0;
    int rc = -1;

    while (r->p < r->end) {
        uint32_t field = 0;
        int wire = 0;
        if (read_tag(r, &field, &wire) != 0) goto done;
        switch (field) {
            case 1: { /* dims */
                if (wire == 2) {
                    const uint8_t *data = NULL;
                    size_t len = 0;
                    if (read_slice(r, &data, &len) != 0) goto done;
                    Reader sub = {data, data + len, r->err, r->err_len};
                    while (sub.p < sub.end) {
                        uint64_t value = 0;
                        if (read_varint(&sub, &value) != 0) goto done;
                        if (int64_push(r, &dims, (int64_t)value) != 0) goto done;
                    }
                } else if (wire == 0) {
                    uint64_t value = 0;
                    if (read_varint(r, &value) != 0) goto done;
                    if (int64_push(r, &dims, (int64_t)value) != 0) goto done;
                } else {
                    parse_error(r, "invalid dims wire type");
                    goto done;
                }
                break;
            }
            case 2: { /* data_type */
                uint64_t value = 0;
                if (read_varint(r, &value) != 0) goto done;
                data_type = (int)value;
                break;
            }
            case 4: { /* float_data */
                if (wire == 2) {
                    const uint8_t *data = NULL;
                    size_t len = 0;
                    if (read_slice(r, &data, &len) != 0) goto done;
                    if (len % 4 != 0) {
                        parse_error(r, "float_data has bad length");
                        goto done;
                    }
                    int count = (int)(len / 4);
                    int need = n_float_data + count;
                    if (need > cap_float_data) {
                        int cap = cap_float_data ? cap_float_data : 8;
                        while (cap < need) cap *= 2;
                        float *p = (float *)dc_realloc(float_data,
                                                       (size_t)cap * sizeof(float),
                                                       r->err, r->err_len);
                        if (p == NULL) goto done;
                        float_data = p;
                        cap_float_data = cap;
                    }
                    for (int i = 0; i < count; i++) {
                        memcpy(&float_data[n_float_data++], data + i * 4, 4);
                    }
                } else if (wire == 5) {
                    if (r->end - r->p < 4) {
                        parse_error(r, "truncated float_data");
                        goto done;
                    }
                    int need = n_float_data + 1;
                    if (need > cap_float_data) {
                        int cap = cap_float_data ? cap_float_data * 2 : 8;
                        float *p = (float *)dc_realloc(float_data,
                                                       (size_t)cap * sizeof(float),
                                                       r->err, r->err_len);
                        if (p == NULL) goto done;
                        float_data = p;
                        cap_float_data = cap;
                    }
                    memcpy(&float_data[n_float_data++], r->p, 4);
                    r->p += 4;
                } else {
                    parse_error(r, "invalid float_data wire type");
                    goto done;
                }
                break;
            }
            case 5: { /* int32_data */
                if (wire == 2) {
                    const uint8_t *data = NULL;
                    size_t len = 0;
                    if (read_slice(r, &data, &len) != 0) goto done;
                    Reader sub = {data, data + len, r->err, r->err_len};
                    while (sub.p < sub.end) {
                        uint64_t value = 0;
                        if (read_varint(&sub, &value) != 0) goto done;
                        int need = n_int32_data + 1;
                        if (need > cap_int32_data) {
                            int cap = cap_int32_data ? cap_int32_data * 2 : 8;
                            int32_t *p = (int32_t *)dc_realloc(
                                int32_data, (size_t)cap * sizeof(int32_t),
                                r->err, r->err_len);
                            if (p == NULL) goto done;
                            int32_data = p;
                            cap_int32_data = cap;
                        }
                        int32_data[n_int32_data++] = (int32_t)value;
                    }
                } else if (wire == 0) {
                    uint64_t value = 0;
                    if (read_varint(r, &value) != 0) goto done;
                    int need = n_int32_data + 1;
                    if (need > cap_int32_data) {
                        int cap = cap_int32_data ? cap_int32_data * 2 : 8;
                        int32_t *p = (int32_t *)dc_realloc(
                            int32_data, (size_t)cap * sizeof(int32_t),
                            r->err, r->err_len);
                        if (p == NULL) goto done;
                        int32_data = p;
                        cap_int32_data = cap;
                    }
                    int32_data[n_int32_data++] = (int32_t)value;
                } else {
                    parse_error(r, "invalid int32_data wire type");
                    goto done;
                }
                break;
            }
            case 7: { /* int64_data */
                if (wire == 2) {
                    const uint8_t *data = NULL;
                    size_t len = 0;
                    if (read_slice(r, &data, &len) != 0) goto done;
                    Reader sub = {data, data + len, r->err, r->err_len};
                    while (sub.p < sub.end) {
                        uint64_t value = 0;
                        if (read_varint(&sub, &value) != 0) goto done;
                        if (int64_push(r, &int64_data, (int64_t)value) != 0) goto done;
                    }
                } else if (wire == 0) {
                    uint64_t value = 0;
                    if (read_varint(r, &value) != 0) goto done;
                    if (int64_push(r, &int64_data, (int64_t)value) != 0) goto done;
                } else {
                    parse_error(r, "invalid int64_data wire type");
                    goto done;
                }
                break;
            }
            case 8: { /* name */
                free(tensor->name);
                tensor->name = read_string_copy(r);
                if (tensor->name == NULL) goto done;
                break;
            }
            case 9: { /* raw_data */
                if (read_slice(r, &raw, &raw_len) != 0) goto done;
                break;
            }
            case 13: { /* external_data */
                external = 1;
                if (skip_wire(r, wire) != 0) goto done;
                break;
            }
            case 14: { /* data_location */
                uint64_t value = 0;
                if (read_varint(r, &value) != 0) goto done;
                data_location = (int)value;
                break;
            }
            default:
                if (skip_wire(r, wire) != 0) goto done;
                break;
        }
    }

    if (external || data_location != 0) {
        parse_error(r, "external tensor data is not supported");
        goto done;
    }
    if (data_type == 0) {
        parse_error(r, "tensor has no data_type");
        goto done;
    }
    tensor->data_type = data_type;
    tensor->rank = dims.n;
    size_t count = 1;
    for (int i = 0; i < dims.n; i++) {
        if (dims.v[i] < 0) {
            parse_error(r, "tensor has a negative dimension");
            goto done;
        }
        if ((uint64_t)dims.v[i] != 0 && count > SIZE_MAX / (uint64_t)dims.v[i]) {
            parse_error(r, "tensor element count overflow");
            goto done;
        }
        count *= (size_t)dims.v[i];
    }
    if (dims.n > 0) {
        tensor->dims = dims.v;
        dims.v = NULL;
    }
    tensor->count = count;

    switch (data_type) {
        case DC_ONNX_FLOAT: {
            float *out = (float *)dc_malloc(count * sizeof(float), r->err, r->err_len);
            if (out == NULL) goto done;
            if (raw != NULL) {
                if (raw_len != count * 4) {
                    free(out);
                    parse_error(r, "float tensor raw_data has wrong size");
                    goto done;
                }
                for (size_t i = 0; i < count; i++) {
                    memcpy(&out[i], raw + i * 4, 4);
                }
            } else if ((size_t)n_float_data == count) {
                memcpy(out, float_data, count * sizeof(float));
            } else {
                free(out);
                parse_error(r, "float tensor has no usable data");
                goto done;
            }
            tensor->data = out;
            break;
        }
        case DC_ONNX_INT8: {
            int8_t *out = (int8_t *)dc_malloc(count, r->err, r->err_len);
            if (out == NULL) goto done;
            if (raw != NULL) {
                if (raw_len != count) {
                    free(out);
                    parse_error(r, "int8 tensor raw_data has wrong size");
                    goto done;
                }
                memcpy(out, raw, count);
            } else if ((size_t)n_int32_data == count) {
                for (size_t i = 0; i < count; i++) out[i] = (int8_t)int32_data[i];
            } else {
                free(out);
                parse_error(r, "int8 tensor has no usable data");
                goto done;
            }
            tensor->data = out;
            break;
        }
        case DC_ONNX_UINT8: {
            uint8_t *out = (uint8_t *)dc_malloc(count, r->err, r->err_len);
            if (out == NULL) goto done;
            if (raw != NULL) {
                if (raw_len != count) {
                    free(out);
                    parse_error(r, "uint8 tensor raw_data has wrong size");
                    goto done;
                }
                memcpy(out, raw, count);
            } else if ((size_t)n_int32_data == count) {
                for (size_t i = 0; i < count; i++) out[i] = (uint8_t)int32_data[i];
            } else {
                free(out);
                parse_error(r, "uint8 tensor has no usable data");
                goto done;
            }
            tensor->data = out;
            break;
        }
        case DC_ONNX_INT32: {
            int32_t *out = (int32_t *)dc_malloc(count * sizeof(int32_t),
                                                r->err, r->err_len);
            if (out == NULL) goto done;
            if (raw != NULL) {
                if (raw_len != count * 4) {
                    free(out);
                    parse_error(r, "int32 tensor raw_data has wrong size");
                    goto done;
                }
                for (size_t i = 0; i < count; i++) {
                    memcpy(&out[i], raw + i * 4, 4);
                }
            } else if ((size_t)n_int32_data == count) {
                memcpy(out, int32_data, count * sizeof(int32_t));
            } else {
                free(out);
                parse_error(r, "int32 tensor has no usable data");
                goto done;
            }
            tensor->data = out;
            break;
        }
        case DC_ONNX_INT64: {
            int64_t *out = (int64_t *)dc_malloc(count * sizeof(int64_t),
                                                r->err, r->err_len);
            if (out == NULL) goto done;
            if (raw != NULL) {
                if (raw_len != count * 8) {
                    free(out);
                    parse_error(r, "int64 tensor raw_data has wrong size");
                    goto done;
                }
                for (size_t i = 0; i < count; i++) {
                    memcpy(&out[i], raw + i * 8, 8);
                }
            } else if ((size_t)int64_data.n == count) {
                memcpy(out, int64_data.v, count * sizeof(int64_t));
            } else {
                free(out);
                parse_error(r, "int64 tensor has no usable data");
                goto done;
            }
            tensor->data = out;
            break;
        }
        default:
            parse_error(r, "unsupported tensor data type");
            goto done;
    }
    rc = 0;

done:
    int64vec_free(&dims);
    free(float_data);
    free(int32_data);
    int64vec_free(&int64_data);
    if (rc != 0) {
        free(tensor->name);
        free(tensor->dims);
        free(tensor->data);
        memset(tensor, 0, sizeof(*tensor));
    }
    return rc;
}

static int parse_tensor_submessage(Reader *r, DcOnnxModel *model) {
    const uint8_t *data = NULL;
    size_t len = 0;
    if (read_slice(r, &data, &len) != 0) {
        return -1;
    }
    Reader sub = {data, data + len, r->err, r->err_len};
    DcOnnxTensor tensor;
    if (parse_tensor(&sub, &tensor) != 0) {
        return -1;
    }
    DcOnnxTensor *p = (DcOnnxTensor *)dc_realloc(
        model->inits, (size_t)(model->n_inits + 1) * sizeof(DcOnnxTensor),
        r->err, r->err_len);
    if (p == NULL) {
        free(tensor.name);
        free(tensor.dims);
        free(tensor.data);
        return -1;
    }
    model->inits = p;
    model->inits[model->n_inits++] = tensor;
    return 0;
}

static int parse_graph(Reader *r, DcOnnxModel *model) {
    while (r->p < r->end) {
        uint32_t field = 0;
        int wire = 0;
        if (read_tag(r, &field, &wire) != 0) return -1;
        if (field == 1) {
            if (parse_node_submessage(r, model) != 0) return -1;
        } else if (field == 5) {
            if (parse_tensor_submessage(r, model) != 0) return -1;
        } else {
            if (skip_wire(r, wire) != 0) return -1;
        }
    }
    return 0;
}

int dc_onnx_load(const char *path, DcOnnxModel *model,
                 char *err, size_t err_len) {
    memset(model, 0, sizeof(*model));
    uint8_t *file = NULL;
    size_t file_len = 0;
    if (dc_read_file(path, &file, &file_len, err, err_len) != 0) {
        return -1;
    }
    Reader r = {file, file + file_len, err, err_len};
    if (err != NULL && err_len > 0) {
        err[0] = '\0';
    }
    int found_graph = 0;
    int rc = -1;
    while (r.p < r.end) {
        uint32_t field = 0;
        int wire = 0;
        if (read_tag(&r, &field, &wire) != 0) goto done;
        if (field == 7) {
            const uint8_t *data = NULL;
            size_t len = 0;
            if (read_slice(&r, &data, &len) != 0) goto done;
            Reader sub = {data, data + len, err, err_len};
            if (parse_graph(&sub, model) != 0) goto done;
            found_graph = 1;
        } else {
            if (skip_wire(&r, wire) != 0) goto done;
        }
    }
    if (!found_graph) {
        dc_set_error(err, err_len, "ONNX file has no graph");
        goto done;
    }
    rc = 0;

done:
    free(file);
    if (rc != 0) {
        dc_onnx_free(model);
    }
    return rc;
}

void dc_onnx_free(DcOnnxModel *model) {
    for (int i = 0; i < model->n_nodes; i++) {
        DcOnnxNode *n = &model->nodes[i];
        free(n->name);
        free(n->op_type);
        for (int j = 0; j < n->n_inputs; j++) free(n->inputs[j]);
        free(n->inputs);
        for (int j = 0; j < n->n_outputs; j++) free(n->outputs[j]);
        free(n->outputs);
        for (int j = 0; j < n->n_attrs; j++) attr_free(&n->attrs[j]);
        free(n->attrs);
    }
    free(model->nodes);
    for (int i = 0; i < model->n_inits; i++) {
        free(model->inits[i].name);
        free(model->inits[i].dims);
        free(model->inits[i].data);
    }
    free(model->inits);
    memset(model, 0, sizeof(*model));
}

const DcOnnxTensor *dc_onnx_find_init(const DcOnnxModel *model, const char *name) {
    if (model == NULL || name == NULL) {
        return NULL;
    }
    for (int i = 0; i < model->n_inits; i++) {
        if (model->inits[i].name != NULL && strcmp(model->inits[i].name, name) == 0) {
            return &model->inits[i];
        }
    }
    return NULL;
}

const DcOnnxNode *dc_onnx_find_node_output(const DcOnnxModel *model,
                                           const char *output) {
    if (model == NULL || output == NULL) {
        return NULL;
    }
    for (int i = 0; i < model->n_nodes; i++) {
        const DcOnnxNode *n = &model->nodes[i];
        for (int j = 0; j < n->n_outputs; j++) {
            if (n->outputs[j] != NULL && strcmp(n->outputs[j], output) == 0) {
                return n;
            }
        }
    }
    return NULL;
}

const DcOnnxNode *dc_onnx_find_node_input(const DcOnnxModel *model,
                                          const char *input) {
    if (model == NULL || input == NULL) {
        return NULL;
    }
    for (int i = 0; i < model->n_nodes; i++) {
        const DcOnnxNode *n = &model->nodes[i];
        for (int j = 0; j < n->n_inputs; j++) {
            if (n->inputs[j] != NULL && strcmp(n->inputs[j], input) == 0) {
                return n;
            }
        }
    }
    return NULL;
}

const DcOnnxAttr *dc_onnx_node_attr(const DcOnnxNode *node, const char *name) {
    if (node == NULL || name == NULL) {
        return NULL;
    }
    for (int i = 0; i < node->n_attrs; i++) {
        if (node->attrs[i].name != NULL && strcmp(node->attrs[i].name, name) == 0) {
            return &node->attrs[i];
        }
    }
    return NULL;
}

int64_t dc_onnx_attr_int(const DcOnnxNode *node, const char *name, int64_t def) {
    const DcOnnxAttr *a = dc_onnx_node_attr(node, name);
    if (a == NULL || a->type != 2) {
        return def;
    }
    return a->i;
}

const int64_t *dc_onnx_attr_ints(const DcOnnxNode *node, const char *name,
                                 int *count) {
    const DcOnnxAttr *a = dc_onnx_node_attr(node, name);
    if (a == NULL || a->type != 5) {
        if (count != NULL) *count = 0;
        return NULL;
    }
    if (count != NULL) *count = a->n_ints;
    return a->ints;
}

const char *dc_onnx_attr_str(const DcOnnxNode *node, const char *name) {
    const DcOnnxAttr *a = dc_onnx_node_attr(node, name);
    if (a == NULL || a->type != 3) {
        return NULL;
    }
    return a->s;
}
