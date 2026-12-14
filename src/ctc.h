#ifndef DC_CTC_H
#define DC_CTC_H

#include <stddef.h>

enum {
    DC_SYM_NONE = 0,
    DC_SYM_CHAR = 1,
    DC_SYM_SPACE = 2
};

typedef struct {
    char ch;
    int start_frame;
    int end_frame;
} DcSpan;

typedef struct {
    DcSpan *v;
    int n;
    int cap;
} DcSpans;

typedef struct {
    char *text;
    int prepend_space;
} DcLaneText;

void dc_spans_free(DcSpans *spans);
void dc_lane_text_free(DcLaneText *lane);

int dc_char_is_space(char c);

int dc_decode_ctc_greedy(const float *scores, int frames, int classes,
                         const char *chars, int n_chars,
                         int blank_index, int space_index,
                         int word_boundary_frames,
                         int previous_symbol, int blank_frames,
                         DcSpans *spans, int **argmax,
                         char *err, size_t err_len);

int dc_lane_text(const DcSpans *spans, int prepend_space,
                 DcLaneText *out, char *err, size_t err_len);

#endif
