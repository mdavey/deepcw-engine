#include "ctc.h"
#include "util.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

int dc_char_is_space(char c) {
    return isspace((unsigned char)c) != 0;
}

void dc_spans_free(DcSpans *spans) {
    free(spans->v);
    memset(spans, 0, sizeof(*spans));
}

static int span_push(DcSpans *spans, char ch, int start, int end,
                     char *err, size_t err_len) {
    if (spans->n == spans->cap) {
        int cap = spans->cap ? spans->cap * 2 : 32;
        DcSpan *p = (DcSpan *)dc_realloc(spans->v, (size_t)cap * sizeof(DcSpan),
                                         err, err_len);
        if (p == NULL) {
            return -1;
        }
        spans->v = p;
        spans->cap = cap;
    }
    spans->v[spans->n].ch = ch;
    spans->v[spans->n].start_frame = start;
    spans->v[spans->n].end_frame = end;
    spans->n++;
    return 0;
}

void dc_lane_text_free(DcLaneText *lane) {
    free(lane->text);
    lane->text = NULL;
    lane->prepend_space = 0;
}

int dc_decode_ctc_greedy(const float *scores, int frames, int classes,
                         const char *chars, int n_chars,
                         int blank_index, int space_index,
                         int word_boundary_frames,
                         int previous_symbol, int blank_frames,
                         DcSpans *spans, int **argmax_out,
                         char *err, size_t err_len) {
    memset(spans, 0, sizeof(*spans));
    *argmax_out = NULL;
    int *argmax = (int *)dc_malloc((size_t)frames * sizeof(int), err, err_len);
    int *indices = (int *)dc_malloc((size_t)frames * sizeof(int), err, err_len);
    if (argmax == NULL || indices == NULL) {
        free(argmax);
        free(indices);
        return -1;
    }
    for (int f = 0; f < frames; f++) {
        const float *row = scores + (size_t)f * classes;
        int best = 0;
        for (int c = 1; c < classes; c++) {
            if (row[c] > row[best]) {
                best = c;
            }
        }
        argmax[f] = best;
        indices[f] = best;
    }

    if (space_index >= 0) {
        int previous = (previous_symbol == DC_SYM_CHAR)
                           ? -2
                           : (previous_symbol == DC_SYM_SPACE ? space_index : -1);
        int frame = 0;
        while (frame < frames) {
            if (indices[frame] != blank_index) {
                previous = indices[frame];
                frame++;
                continue;
            }
            int run_start = frame;
            while (frame < frames && indices[frame] == blank_index) {
                frame++;
            }
            int next = (frame < frames) ? indices[frame] : -1;
            int run_length = frame - run_start + (run_start == 0 ? blank_frames : 0);
            if (run_length >= word_boundary_frames &&
                previous != -1 && previous != space_index &&
                next >= 0 && next != space_index) {
                for (int i = run_start; i < frame; i++) {
                    indices[i] = space_index;
                }
            }
        }
    }

    int previous_index = -1;
    int active = -1;
    for (int f = 0; f < frames; f++) {
        int index = indices[f];
        if (index == blank_index) {
            previous_index = -1;
            active = -1;
            continue;
        }
        if (index == previous_index) {
            if (active >= 0) {
                spans->v[active].end_frame = f;
            }
            continue;
        }
        previous_index = index;
        if (index < 0 || index >= n_chars) {
            active = -1;
            continue;
        }
        if (span_push(spans, chars[index], f, f, err, err_len) != 0) {
            free(argmax);
            free(indices);
            dc_spans_free(spans);
            return -1;
        }
        active = spans->n - 1;
    }

    free(indices);
    *argmax_out = argmax;
    return 0;
}

int dc_lane_text(const DcSpans *spans, int prepend_space,
                 DcLaneText *out, char *err, size_t err_len) {
    memset(out, 0, sizeof(*out));
    DcString text = {0};
    int has_leading_space = prepend_space;
    int pending_space = 0;
    for (int i = 0; i < spans->n; i++) {
        char ch = spans->v[i].ch;
        if (dc_char_is_space(ch)) {
            if (text.n == 0) {
                has_leading_space = 1;
            } else {
                pending_space = 1;
            }
            continue;
        }
        if (pending_space) {
            if (dc_string_append_char(&text, ' ', err, err_len) != 0) {
                dc_string_free(&text);
                return -1;
            }
            pending_space = 0;
        }
        if (dc_string_append_char(&text, ch, err, err_len) != 0) {
            dc_string_free(&text);
            return -1;
        }
    }
    if (text.s == NULL) {
        text.s = (char *)dc_malloc(1, err, err_len);
        if (text.s == NULL) {
            return -1;
        }
        text.s[0] = '\0';
    }
    out->text = text.s;
    out->prepend_space = has_leading_space;
    return 0;
}
