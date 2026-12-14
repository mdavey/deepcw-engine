#ifndef DC_TEST_H
#define DC_TEST_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__)
#define TEST_UNUSED __attribute__((unused))
#else
#define TEST_UNUSED
#endif

static int test_checks = 0;
static int test_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        test_checks++;                                                       \
        if (!(cond)) {                                                       \
            test_failures++;                                                 \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
        }                                                                    \
    } while (0)

#define CHECK_STR(got, want)                                                 \
    do {                                                                     \
        test_checks++;                                                       \
        if (strcmp((got), (want)) != 0) {                                    \
            test_failures++;                                                 \
            fprintf(stderr, "FAIL %s:%d: got '%s', want '%s'\n",             \
                    __FILE__, __LINE__, (got), (want));                      \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(got, want, tol)                                           \
    do {                                                                     \
        test_checks++;                                                       \
        double g_ = (double)(got);                                           \
        double w_ = (double)(want);                                          \
        if (fabs(g_ - w_) > (double)(tol)) {                                 \
            test_failures++;                                                 \
            fprintf(stderr, "FAIL %s:%d: got %.9g, want %.9g (tol %.3g)\n",  \
                    __FILE__, __LINE__, g_, w_, (double)(tol));              \
        }                                                                    \
    } while (0)

static TEST_UNUSED float *test_read_f32(const char *path, size_t *count) {
    *count = 0;
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long size = ftell(f);
    if (size < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    float *data = (float *)malloc((size_t)size ? (size_t)size : 1);
    if (data == NULL) {
        fclose(f);
        return NULL;
    }
    if (fread(data, 1, (size_t)size, f) != (size_t)size) {
        free(data);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *count = (size_t)size / sizeof(float);
    return data;
}

static TEST_UNUSED unsigned char *test_read_bytes(const char *path, size_t *count) {
    *count = 0;
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long size = ftell(f);
    if (size < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    unsigned char *data = (unsigned char *)malloc((size_t)size ? (size_t)size : 1);
    if (data == NULL) {
        fclose(f);
        return NULL;
    }
    if (fread(data, 1, (size_t)size, f) != (size_t)size) {
        free(data);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *count = (size_t)size;
    return data;
}

static int test_summary(const char *name) {
    if (test_failures == 0) {
        printf("%s: %d checks passed\n", name, test_checks);
        return 0;
    }
    printf("%s: %d/%d checks failed\n", name, test_failures, test_checks);
    return 1;
}

#endif
