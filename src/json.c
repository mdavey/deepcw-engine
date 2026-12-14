#include "json.h"
#include "util.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *p;
    const char *end;
    int depth;
    char *err;
    size_t err_len;
} JsonParser;

static void json_error(JsonParser *ps, const char *msg) {
    if (ps->err != NULL && ps->err_len > 0 && ps->err[0] == '\0') {
        dc_set_error(ps->err, ps->err_len, "JSON error: %s", msg);
    }
}

static void skip_ws(JsonParser *ps) {
    while (ps->p < ps->end) {
        char c = *ps->p;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            ps->p++;
        } else {
            break;
        }
    }
}

static DcJson *parse_value(JsonParser *ps);

static int parse_hex4(JsonParser *ps, unsigned *out) {
    if (ps->end - ps->p < 4) {
        json_error(ps, "truncated \\u escape");
        return -1;
    }
    unsigned value = 0;
    for (int i = 0; i < 4; i++) {
        char c = ps->p[i];
        value <<= 4;
        if (c >= '0' && c <= '9') {
            value |= (unsigned)(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            value |= (unsigned)(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            value |= (unsigned)(c - 'A' + 10);
        } else {
            json_error(ps, "invalid \\u escape");
            return -1;
        }
    }
    ps->p += 4;
    *out = value;
    return 0;
}

static char *parse_string_raw(JsonParser *ps) {
    if (ps->p >= ps->end || *ps->p != '"') {
        json_error(ps, "expected string");
        return NULL;
    }
    ps->p++;
    DcString out = {0};
    while (ps->p < ps->end) {
        unsigned char c = (unsigned char)*ps->p++;
        if (c == '"') {
            if (dc_string_reserve(&out, out.n + 1, ps->err, ps->err_len) != 0) {
                dc_string_free(&out);
                return NULL;
            }
            if (out.s == NULL) {
                out.s = (char *)dc_malloc(1, ps->err, ps->err_len);
                if (out.s == NULL) {
                    return NULL;
                }
            }
            out.s[out.n] = '\0';
            return out.s;
        }
        if (c == '\\') {
            if (ps->p >= ps->end) {
                json_error(ps, "truncated escape");
                dc_string_free(&out);
                return NULL;
            }
            char esc = *ps->p++;
            switch (esc) {
                case '"': c = '"'; break;
                case '\\': c = '\\'; break;
                case '/': c = '/'; break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                case 'u': {
                    unsigned cp = 0;
                    if (parse_hex4(ps, &cp) != 0) {
                        dc_string_free(&out);
                        return NULL;
                    }
                    if (cp >= 0xD800 && cp <= 0xDBFF && ps->end - ps->p >= 6 &&
                        ps->p[0] == '\\' && ps->p[1] == 'u') {
                        ps->p += 2;
                        unsigned low = 0;
                        if (parse_hex4(ps, &low) != 0) {
                            dc_string_free(&out);
                            return NULL;
                        }
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (low - 0xDC00u);
                    }
                    char utf8[4];
                    int n = 0;
                    if (cp < 0x80) {
                        utf8[n++] = (char)cp;
                    } else if (cp < 0x800) {
                        utf8[n++] = (char)(0xC0 | (cp >> 6));
                        utf8[n++] = (char)(0x80 | (cp & 0x3F));
                    } else if (cp < 0x10000) {
                        utf8[n++] = (char)(0xE0 | (cp >> 12));
                        utf8[n++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        utf8[n++] = (char)(0x80 | (cp & 0x3F));
                    } else {
                        utf8[n++] = (char)(0xF0 | (cp >> 18));
                        utf8[n++] = (char)(0x80 | ((cp >> 12) & 0x3F));
                        utf8[n++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        utf8[n++] = (char)(0x80 | (cp & 0x3F));
                    }
                    for (int i = 0; i < n; i++) {
                        if (dc_string_append_char(&out, utf8[i], ps->err, ps->err_len) != 0) {
                            dc_string_free(&out);
                            return NULL;
                        }
                    }
                    continue;
                }
                default:
                    json_error(ps, "invalid escape");
                    dc_string_free(&out);
                    return NULL;
            }
        }
        if (dc_string_append_char(&out, (char)c, ps->err, ps->err_len) != 0) {
            dc_string_free(&out);
            return NULL;
        }
    }
    json_error(ps, "unterminated string");
    dc_string_free(&out);
    return NULL;
}

static DcJson *json_new(JsonParser *ps, DcJsonType type) {
    DcJson *v = (DcJson *)dc_calloc(1, sizeof(DcJson), ps->err, ps->err_len);
    if (v != NULL) {
        v->type = type;
    }
    return v;
}

static int json_push(JsonParser *ps, DcJson *parent, char *key, DcJson *child) {
    int n = parent->n + 1;
    DcJson **items = (DcJson **)dc_realloc(parent->items, (size_t)n * sizeof(DcJson *),
                                           ps->err, ps->err_len);
    if (items == NULL) {
        return -1;
    }
    parent->items = items;
    if (parent->type == DC_JSON_OBJ) {
        char **keys = (char **)dc_realloc(parent->keys, (size_t)n * sizeof(char *),
                                          ps->err, ps->err_len);
        if (keys == NULL) {
            return -1;
        }
        parent->keys = keys;
        parent->keys[parent->n] = key;
    }
    parent->items[parent->n] = child;
    parent->n = n;
    return 0;
}

static DcJson *parse_array(JsonParser *ps) {
    DcJson *arr = json_new(ps, DC_JSON_ARR);
    if (arr == NULL) {
        return NULL;
    }
    ps->p++; /* [ */
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == ']') {
        ps->p++;
        return arr;
    }
    for (;;) {
        DcJson *item = parse_value(ps);
        if (item == NULL) {
            dc_json_free(arr);
            return NULL;
        }
        if (json_push(ps, arr, NULL, item) != 0) {
            dc_json_free(item);
            dc_json_free(arr);
            return NULL;
        }
        skip_ws(ps);
        if (ps->p >= ps->end) {
            json_error(ps, "unterminated array");
            dc_json_free(arr);
            return NULL;
        }
        if (*ps->p == ',') {
            ps->p++;
            continue;
        }
        if (*ps->p == ']') {
            ps->p++;
            return arr;
        }
        json_error(ps, "expected ',' or ']'");
        dc_json_free(arr);
        return NULL;
    }
}

static DcJson *parse_object(JsonParser *ps) {
    DcJson *obj = json_new(ps, DC_JSON_OBJ);
    if (obj == NULL) {
        return NULL;
    }
    ps->p++; /* { */
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == '}') {
        ps->p++;
        return obj;
    }
    for (;;) {
        skip_ws(ps);
        char *key = parse_string_raw(ps);
        if (key == NULL) {
            dc_json_free(obj);
            return NULL;
        }
        skip_ws(ps);
        if (ps->p >= ps->end || *ps->p != ':') {
            json_error(ps, "expected ':'");
            free(key);
            dc_json_free(obj);
            return NULL;
        }
        ps->p++;
        DcJson *item = parse_value(ps);
        if (item == NULL) {
            free(key);
            dc_json_free(obj);
            return NULL;
        }
        if (json_push(ps, obj, key, item) != 0) {
            free(key);
            dc_json_free(item);
            dc_json_free(obj);
            return NULL;
        }
        skip_ws(ps);
        if (ps->p >= ps->end) {
            json_error(ps, "unterminated object");
            dc_json_free(obj);
            return NULL;
        }
        if (*ps->p == ',') {
            ps->p++;
            continue;
        }
        if (*ps->p == '}') {
            ps->p++;
            return obj;
        }
        json_error(ps, "expected ',' or '}'");
        dc_json_free(obj);
        return NULL;
    }
}

static DcJson *parse_number(JsonParser *ps) {
    const char *start = ps->p;
    char buf[64];
    size_t n = 0;
    while (ps->p < ps->end) {
        char c = *ps->p;
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' ||
            c == 'e' || c == 'E') {
            if (n + 1 >= sizeof(buf)) {
                json_error(ps, "number too long");
                return NULL;
            }
            buf[n++] = c;
            ps->p++;
        } else {
            break;
        }
    }
    if (n == 0) {
        json_error(ps, "expected number");
        return NULL;
    }
    buf[n] = '\0';
    char *endptr = NULL;
    double value = strtod(buf, &endptr);
    if (endptr == NULL || *endptr != '\0') {
        json_error(ps, "invalid number");
        return NULL;
    }
    (void)start;
    DcJson *v = json_new(ps, DC_JSON_NUM);
    if (v != NULL) {
        v->num = value;
    }
    return v;
}

static int match_word(JsonParser *ps, const char *word) {
    size_t n = strlen(word);
    if ((size_t)(ps->end - ps->p) < n || memcmp(ps->p, word, n) != 0) {
        return 0;
    }
    ps->p += n;
    return 1;
}

static DcJson *parse_value(JsonParser *ps) {
    skip_ws(ps);
    if (ps->p >= ps->end) {
        json_error(ps, "unexpected end of input");
        return NULL;
    }
    if (ps->depth++ > 64) {
        json_error(ps, "nesting too deep");
        return NULL;
    }
    DcJson *v = NULL;
    char c = *ps->p;
    if (c == '{') {
        v = parse_object(ps);
    } else if (c == '[') {
        v = parse_array(ps);
    } else if (c == '"') {
        char *s = parse_string_raw(ps);
        if (s != NULL) {
            v = json_new(ps, DC_JSON_STR);
            if (v != NULL) {
                v->str = s;
            } else {
                free(s);
            }
        }
    } else if (c == 't' && match_word(ps, "true")) {
        v = json_new(ps, DC_JSON_BOOL);
        if (v != NULL) {
            v->boolean = 1;
        }
    } else if (c == 'f' && match_word(ps, "false")) {
        v = json_new(ps, DC_JSON_BOOL);
        if (v != NULL) {
            v->boolean = 0;
        }
    } else if (c == 'n' && match_word(ps, "null")) {
        v = json_new(ps, DC_JSON_NULL);
    } else {
        v = parse_number(ps);
    }
    ps->depth--;
    return v;
}

DcJson *dc_json_parse(const char *text, size_t len, char *err, size_t err_len) {
    JsonParser ps;
    ps.p = text;
    ps.end = text + len;
    ps.depth = 0;
    ps.err = err;
    ps.err_len = err_len;
    if (err != NULL && err_len > 0) {
        err[0] = '\0';
    }
    DcJson *v = parse_value(&ps);
    if (v == NULL) {
        return NULL;
    }
    skip_ws(&ps);
    if (ps.p != ps.end) {
        json_error(&ps, "trailing data");
        dc_json_free(v);
        return NULL;
    }
    return v;
}

void dc_json_free(DcJson *json) {
    if (json == NULL) {
        return;
    }
    if (json->type == DC_JSON_OBJ) {
        for (int i = 0; i < json->n; i++) {
            free(json->keys[i]);
        }
        free(json->keys);
    }
    for (int i = 0; i < json->n; i++) {
        dc_json_free(json->items[i]);
    }
    free(json->items);
    free(json->str);
    free(json);
}

const DcJson *dc_json_get(const DcJson *obj, const char *key) {
    if (obj == NULL || obj->type != DC_JSON_OBJ) {
        return NULL;
    }
    for (int i = 0; i < obj->n; i++) {
        if (strcmp(obj->keys[i], key) == 0) {
            return obj->items[i];
        }
    }
    return NULL;
}

const DcJson *dc_json_at(const DcJson *arr, int index) {
    if (arr == NULL || (arr->type != DC_JSON_ARR && arr->type != DC_JSON_OBJ) ||
        index < 0 || index >= arr->n) {
        return NULL;
    }
    return arr->items[index];
}

int dc_json_len(const DcJson *json) {
    if (json == NULL) {
        return 0;
    }
    if (json->type == DC_JSON_ARR || json->type == DC_JSON_OBJ) {
        return json->n;
    }
    return 0;
}

const char *dc_json_str(const DcJson *json) {
    if (json == NULL || json->type != DC_JSON_STR) {
        return NULL;
    }
    return json->str;
}

double dc_json_num(const DcJson *json) {
    if (json == NULL || json->type != DC_JSON_NUM) {
        return 0.0;
    }
    return json->num;
}

int dc_json_int(const DcJson *json) {
    return (int)dc_json_num(json);
}

static int require_num(const DcJson *obj, const char *key, double *out,
                       char *err, size_t err_len) {
    const DcJson *v = dc_json_get(obj, key);
    if (v == NULL || v->type != DC_JSON_NUM) {
        dc_set_error(err, err_len, "metadata is missing numeric field '%s'", key);
        return -1;
    }
    *out = v->num;
    return 0;
}

int dc_metadata_load(const char *path, DcMetadata *meta,
                     char *err, size_t err_len) {
    memset(meta, 0, sizeof(*meta));
    uint8_t *raw = NULL;
    size_t raw_len = 0;
    if (dc_read_file(path, &raw, &raw_len, err, err_len) != 0) {
        return -1;
    }
    char *text = (char *)dc_malloc(raw_len + 1, err, err_len);
    if (text == NULL) {
        free(raw);
        return -1;
    }
    memcpy(text, raw, raw_len);
    text[raw_len] = '\0';
    free(raw);

    DcJson *root = dc_json_parse(text, raw_len, err, err_len);
    free(text);
    if (root == NULL) {
        return -1;
    }
    if (root->type != DC_JSON_OBJ) {
        dc_set_error(err, err_len, "metadata root is not a JSON object");
        dc_json_free(root);
        return -1;
    }

    int rc = -1;
    const DcJson *chars = dc_json_get(root, "chars");
    if (chars == NULL || chars->type != DC_JSON_ARR) {
        dc_set_error(err, err_len, "metadata is missing 'chars' array");
        goto done;
    }
    if (chars->n > (int)sizeof(meta->chars)) {
        dc_set_error(err, err_len, "too many characters in metadata");
        goto done;
    }
    for (int i = 0; i < chars->n; i++) {
        const DcJson *item = dc_json_at(chars, i);
        const char *s = dc_json_str(item);
        if (s == NULL || s[0] == '\0' || s[1] != '\0') {
            dc_set_error(err, err_len, "metadata chars[%d] is not a single character", i);
            goto done;
        }
        meta->chars[i] = s[0];
    }
    meta->n_chars = chars->n;

    double num = 0;
    if (require_num(root, "blank_index", &num, err, err_len) != 0) goto done;
    meta->blank_index = (int)num;
    if (require_num(root, "sample_rate", &num, err, err_len) != 0) goto done;
    meta->sample_rate = (int)num;
    if (require_num(root, "fft_length", &num, err, err_len) != 0) goto done;
    meta->fft_length = (int)num;
    if (require_num(root, "hop_length", &num, err, err_len) != 0) goto done;
    meta->hop_length = (int)num;
    if (require_num(root, "spectrogram_min_freq_hz", &meta->min_hz, err, err_len) != 0) goto done;
    if (require_num(root, "spectrogram_max_freq_hz", &meta->max_hz, err, err_len) != 0) goto done;
    if (require_num(root, "spectrogram_frequency_bins", &num, err, err_len) != 0) goto done;
    meta->frequency_bins = (int)num;
    if (require_num(root, "num_classes", &num, err, err_len) != 0) goto done;
    meta->num_classes = (int)num;

    const DcJson *win = dc_json_get(root, "win_length");
    meta->win_length = (win && win->type == DC_JSON_NUM) ? (int)win->num
                                                        : meta->fft_length;
    const DcJson *stride = dc_json_get(root, "output_time_stride");
    meta->output_time_stride = (stride && stride->type == DC_JSON_NUM)
                                   ? (int)stride->num
                                   : 1;
    const DcJson *quant = dc_json_get(root, "noise_level_quantile");
    meta->noise_quantile = (quant && quant->type == DC_JSON_NUM) ? quant->num : 0.9;

    const char *norm = dc_json_str(dc_json_get(root, "normalization"));
    if (norm == NULL) {
        dc_set_error(err, err_len, "metadata is missing 'normalization'");
        goto done;
    }
    if (strlen(norm) >= sizeof(meta->normalization)) {
        dc_set_error(err, err_len, "normalization string is too long");
        goto done;
    }
    memcpy(meta->normalization, norm, strlen(norm) + 1);

    if (meta->sample_rate <= 0 || meta->fft_length <= 0 || meta->hop_length <= 0) {
        dc_set_error(err, err_len, "metadata has invalid audio parameters");
        goto done;
    }
    if ((meta->fft_length & (meta->fft_length - 1)) != 0) {
        dc_set_error(err, err_len, "fft_length must be a power of two");
        goto done;
    }
    if (meta->win_length > meta->fft_length) {
        dc_set_error(err, err_len, "win_length exceeds fft_length");
        goto done;
    }
    if (meta->frequency_bins <= 0) {
        dc_set_error(err, err_len, "frequency_bins must be positive");
        goto done;
    }
    if (meta->blank_index < 0 || meta->blank_index >= meta->num_classes) {
        dc_set_error(err, err_len, "blank_index is outside num_classes");
        goto done;
    }
    if (strncmp(meta->normalization, "noise_q", 7) != 0 ||
        strlen(meta->normalization) < 13 ||
        strcmp(meta->normalization + strlen(meta->normalization) - 6, "_log1p") != 0) {
        dc_set_error(err, err_len, "unsupported normalization '%s'", meta->normalization);
        goto done;
    }
    rc = 0;

done:
    dc_json_free(root);
    return rc;
}
