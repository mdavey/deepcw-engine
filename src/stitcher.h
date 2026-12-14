#ifndef DC_STITCHER_H
#define DC_STITCHER_H

#include "ctc.h"
#include "json.h"

typedef struct {
    int class_count;
    int hop_length;
    double frames_per_second;
    int max_segment_samples;
    int left_context_frames;
    int freeze_guard_frames;
    int word_boundary_frames;
    int blank_index;
    int space_index;
    int n_chars;
    char chars[64];

    int row_base;
    float *sums;
    float *weights;
    int rows_cap;

    int covered_end;
    int frozen_end;
    int committed_end;
    int previous_symbol;
    int blank_frames;
    int has_committed_text;
} DcStitcher;

int dc_stitcher_init(DcStitcher *s, const DcMetadata *meta,
                     char *err, size_t err_len);
void dc_stitcher_reset(DcStitcher *s);
void dc_stitcher_free(DcStitcher *s);

int dc_stitcher_add_window(DcStitcher *s, int start_frame,
                           const float *logits, int frames, int is_final,
                           char *err, size_t err_len);

int dc_stitcher_take(DcStitcher *s, int is_final,
                     DcLaneText *committed, DcLaneText *pending,
                     char *err, size_t err_len);

int dc_stitcher_context_start_frame(const DcStitcher *s);
int dc_stitcher_window_start_frame(const DcStitcher *s, int end_sample);

#endif
