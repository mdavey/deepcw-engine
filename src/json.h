#ifndef DC_JSON_H
#define DC_JSON_H

#include <stddef.h>

typedef enum {
    DC_JSON_NULL = 0,
    DC_JSON_BOOL,
    DC_JSON_NUM,
    DC_JSON_STR,
    DC_JSON_ARR,
    DC_JSON_OBJ
} DcJsonType;

typedef struct DcJson DcJson;
struct DcJson {
    DcJsonType type;
    double num;
    int boolean;
    char *str;
    DcJson **items;
    char **keys;
    int n;
};

DcJson *dc_json_parse(const char *text, size_t len, char *err, size_t err_len);
void dc_json_free(DcJson *json);

const DcJson *dc_json_get(const DcJson *obj, const char *key);
const DcJson *dc_json_at(const DcJson *arr, int index);
int dc_json_len(const DcJson *json);
const char *dc_json_str(const DcJson *json);
double dc_json_num(const DcJson *json);
int dc_json_int(const DcJson *json);

typedef struct {
    char chars[64];
    int n_chars;
    int blank_index;
    int sample_rate;
    int fft_length;
    int win_length;
    int hop_length;
    int output_time_stride;
    double min_hz;
    double max_hz;
    int frequency_bins;
    char normalization[64];
    double noise_quantile;
    int num_classes;
} DcMetadata;

int dc_metadata_load(const char *path, DcMetadata *meta,
                     char *err, size_t err_len);

#endif
