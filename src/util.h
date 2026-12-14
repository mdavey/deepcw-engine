#ifndef DC_UTIL_H
#define DC_UTIL_H

#include <stddef.h>
#include <stdint.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

void dc_set_error(char *err, size_t err_len, const char *fmt, ...);

void *dc_malloc(size_t n, char *err, size_t err_len);
void *dc_calloc(size_t n, size_t size, char *err, size_t err_len);
void *dc_realloc(void *ptr, size_t n, char *err, size_t err_len);
char *dc_strdup(const char *s, char *err, size_t err_len);

int dc_read_file(const char *path, uint8_t **data, size_t *size,
                 char *err, size_t err_len);

uint32_t dc_fnv1a(const void *data, size_t len);

typedef struct {
    float *v;
    size_t n;
    size_t cap;
} DcFloats;

int dc_floats_reserve(DcFloats *a, size_t n, char *err, size_t err_len);
int dc_floats_push(DcFloats *a, float value, char *err, size_t err_len);
int dc_floats_append(DcFloats *a, const float *values, size_t n,
                     char *err, size_t err_len);
void dc_floats_free(DcFloats *a);

typedef struct {
    char *s;
    size_t n;
    size_t cap;
} DcString;

int dc_string_reserve(DcString *s, size_t n, char *err, size_t err_len);
int dc_string_append_n(DcString *s, const char *text, size_t n,
                       char *err, size_t err_len);
int dc_string_append(DcString *s, const char *text, char *err, size_t err_len);
int dc_string_append_char(DcString *s, char c, char *err, size_t err_len);
void dc_string_free(DcString *s);

#endif
