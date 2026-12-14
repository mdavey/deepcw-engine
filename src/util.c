#include "util.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void dc_set_error(char *err, size_t err_len, const char *fmt, ...) {
    if (err == NULL || err_len == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_len, fmt, ap);
    va_end(ap);
}

void *dc_malloc(size_t n, char *err, size_t err_len) {
    if (n == 0) {
        n = 1;
    }
    void *p = malloc(n);
    if (p == NULL) {
        dc_set_error(err, err_len, "out of memory allocating %zu bytes", n);
    }
    return p;
}

void *dc_calloc(size_t n, size_t size, char *err, size_t err_len) {
    if (n == 0 || size == 0) {
        n = 1;
        size = 1;
    }
    void *p = calloc(n, size);
    if (p == NULL) {
        dc_set_error(err, err_len, "out of memory allocating %zu bytes", n * size);
    }
    return p;
}

void *dc_realloc(void *ptr, size_t n, char *err, size_t err_len) {
    if (n == 0) {
        n = 1;
    }
    void *p = realloc(ptr, n);
    if (p == NULL) {
        dc_set_error(err, err_len, "out of memory reallocating %zu bytes", n);
    }
    return p;
}

char *dc_strdup(const char *s, char *err, size_t err_len) {
    if (s == NULL) {
        s = "";
    }
    size_t n = strlen(s);
    char *p = (char *)dc_malloc(n + 1, err, err_len);
    if (p != NULL) {
        memcpy(p, s, n + 1);
    }
    return p;
}

int dc_read_file(const char *path, uint8_t **data, size_t *size,
                 char *err, size_t err_len) {
    *data = NULL;
    *size = 0;
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        dc_set_error(err, err_len, "cannot open '%s'", path);
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        dc_set_error(err, err_len, "cannot seek '%s'", path);
        fclose(f);
        return -1;
    }
    long end = ftell(f);
    if (end < 0) {
        dc_set_error(err, err_len, "cannot tell size of '%s'", path);
        fclose(f);
        return -1;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        dc_set_error(err, err_len, "cannot rewind '%s'", path);
        fclose(f);
        return -1;
    }
    size_t n = (size_t)end;
    uint8_t *buf = (uint8_t *)dc_malloc(n ? n : 1, err, err_len);
    if (buf == NULL) {
        fclose(f);
        return -1;
    }
    size_t got = fread(buf, 1, n, f);
    if (got != n) {
        dc_set_error(err, err_len, "short read from '%s'", path);
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    *data = buf;
    *size = n;
    return 0;
}

uint32_t dc_fnv1a(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        hash ^= p[i];
        hash *= 16777619u;
    }
    return hash;
}

int dc_floats_reserve(DcFloats *a, size_t n, char *err, size_t err_len) {
    if (n <= a->cap) {
        return 0;
    }
    size_t cap = a->cap ? a->cap : 64;
    while (cap < n) {
        cap *= 2;
    }
    float *v = (float *)dc_realloc(a->v, cap * sizeof(float), err, err_len);
    if (v == NULL) {
        return -1;
    }
    a->v = v;
    a->cap = cap;
    return 0;
}

int dc_floats_push(DcFloats *a, float value, char *err, size_t err_len) {
    if (dc_floats_reserve(a, a->n + 1, err, err_len) != 0) {
        return -1;
    }
    a->v[a->n++] = value;
    return 0;
}

int dc_floats_append(DcFloats *a, const float *values, size_t n,
                     char *err, size_t err_len) {
    if (dc_floats_reserve(a, a->n + n, err, err_len) != 0) {
        return -1;
    }
    if (n != 0) {
        memcpy(a->v + a->n, values, n * sizeof(float));
        a->n += n;
    }
    return 0;
}

void dc_floats_free(DcFloats *a) {
    free(a->v);
    a->v = NULL;
    a->n = 0;
    a->cap = 0;
}

int dc_string_reserve(DcString *s, size_t n, char *err, size_t err_len) {
    if (n <= s->cap) {
        return 0;
    }
    size_t cap = s->cap ? s->cap : 64;
    while (cap < n) {
        cap *= 2;
    }
    char *p = (char *)dc_realloc(s->s, cap, err, err_len);
    if (p == NULL) {
        return -1;
    }
    s->s = p;
    s->cap = cap;
    return 0;
}

int dc_string_append_n(DcString *s, const char *text, size_t n,
                       char *err, size_t err_len) {
    if (dc_string_reserve(s, s->n + n + 1, err, err_len) != 0) {
        return -1;
    }
    if (n != 0) {
        memcpy(s->s + s->n, text, n);
        s->n += n;
    }
    s->s[s->n] = '\0';
    return 0;
}

int dc_string_append(DcString *s, const char *text, char *err, size_t err_len) {
    return dc_string_append_n(s, text, strlen(text), err, err_len);
}

int dc_string_append_char(DcString *s, char c, char *err, size_t err_len) {
    return dc_string_append_n(s, &c, 1, err, err_len);
}

void dc_string_free(DcString *s) {
    free(s->s);
    s->s = NULL;
    s->n = 0;
    s->cap = 0;
}
