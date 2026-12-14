#include "stitcher.h"
#include "util.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define MAX_SEGMENT_SECONDS 12.0
#define STITCH_LEFT_CONTEXT_SECONDS 4.0
#define STITCH_FREEZE_GUARD_SECONDS 2.0
#define STITCH_LEFT_RAMP_SECONDS 2.0
#define STITCH_RIGHT_RAMP_SECONDS 1.0
#define STITCH_DILATION_FRAMES 1
#define WORD_BOUNDARY_BLANK_HOPS 134.0
#define MIN_VIEW_WEIGHT 1e-3f
#define UNCOVERED_LOG_PROB (-30.0f)

static double smoothstep(double value) {
    double t = value;
    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;
    return t * t * (3.0 - 2.0 * t);
}

int dc_stitcher_init(DcStitcher *s, const DcMetadata *meta,
                     char *err, size_t err_len) {
    memset(s, 0, sizeof(*s));
    s->class_count = meta->num_classes;
    s->blank_index = meta->blank_index;
    s->n_chars = meta->n_chars;
    memcpy(s->chars, meta->chars, sizeof(s->chars));
    s->space_index = -1;
    for (int i = 0; i < s->n_chars; i++) {
        if (s->chars[i] == ' ') {
            s->space_index = i;
            break;
        }
    }
    int stride = meta->output_time_stride > 0 ? meta->output_time_stride : 1;
    s->hop_length = meta->hop_length * stride;
    if (s->hop_length <= 0) {
        dc_set_error(err, err_len, "invalid stitcher hop length");
        return -1;
    }
    s->frames_per_second = (double)meta->sample_rate / (double)s->hop_length;
    s->max_segment_samples = (int)(MAX_SEGMENT_SECONDS * (double)meta->sample_rate);
    s->left_context_frames = (int)llround(STITCH_LEFT_CONTEXT_SECONDS *
                                          (double)meta->sample_rate /
                                          (double)s->hop_length);
    s->freeze_guard_frames = (int)llround(STITCH_FREEZE_GUARD_SECONDS *
                                          (double)meta->sample_rate /
                                          (double)s->hop_length);
    s->word_boundary_frames = (int)ceil(WORD_BOUNDARY_BLANK_HOPS / (double)stride);
    s->previous_symbol = DC_SYM_NONE;
    return 0;
}

void dc_stitcher_reset(DcStitcher *s) {
    if (s->sums != NULL && s->rows_cap > 0) {
        memset(s->sums, 0, (size_t)s->rows_cap * (size_t)s->class_count *
                           sizeof(float));
        memset(s->weights, 0, (size_t)s->rows_cap * sizeof(float));
    }
    s->row_base = 0;
    s->covered_end = 0;
    s->frozen_end = 0;
    s->committed_end = 0;
    s->previous_symbol = DC_SYM_NONE;
    s->blank_frames = 0;
    s->has_committed_text = 0;
}

void dc_stitcher_free(DcStitcher *s) {
    free(s->sums);
    free(s->weights);
    memset(s, 0, sizeof(*s));
}

static int ensure_rows(DcStitcher *s, int end_frame, char *err, size_t err_len) {
    int needed = end_frame - s->row_base;
    if (needed <= s->rows_cap) {
        return 0;
    }
    int old_cap = s->rows_cap;
    int cap = old_cap ? old_cap : 256;
    while (cap < needed) {
        cap *= 2;
    }
    float *sums = (float *)dc_realloc(s->sums,
                                      (size_t)cap * (size_t)s->class_count *
                                      sizeof(float), err, err_len);
    if (sums == NULL) {
        return -1;
    }
    s->sums = sums;
    float *weights = (float *)dc_realloc(s->weights, (size_t)cap * sizeof(float),
                                         err, err_len);
    if (weights == NULL) {
        return -1;
    }
    s->weights = weights;
    if (cap > old_cap) {
        size_t n = (size_t)(cap - old_cap);
        memset(s->sums + (size_t)old_cap * (size_t)s->class_count, 0,
               n * (size_t)s->class_count * sizeof(float));
        memset(s->weights + old_cap, 0, n * sizeof(float));
    }
    s->rows_cap = cap;
    return 0;
}

static void drop_rows_before(DcStitcher *s, int frame) {
    int rows = s->covered_end - s->row_base;
    int drop = frame - s->row_base;
    if (drop > rows) drop = rows;
    if (drop <= 0) return;
    size_t live = (size_t)(rows - drop);
    memmove(s->sums, s->sums + (size_t)drop * (size_t)s->class_count,
            live * (size_t)s->class_count * sizeof(float));
    memmove(s->weights, s->weights + drop, live * sizeof(float));
    /* Clear the now-unused tail; otherwise the next window would accumulate
       onto scores from rows that were already dropped. */
    memset(s->sums + live * (size_t)s->class_count, 0,
           (size_t)drop * (size_t)s->class_count * sizeof(float));
    memset(s->weights + live, 0, (size_t)drop * sizeof(float));
    s->row_base += drop;
}

static void log_softmax_row(float *row, int classes) {
    float maxv = row[0];
    for (int c = 1; c < classes; c++) {
        if (row[c] > maxv) maxv = row[c];
    }
    float sum = 0.0f;
    for (int c = 0; c < classes; c++) {
        sum += expf(row[c] - maxv);
    }
    float logsum = logf(sum) + maxv;
    for (int c = 0; c < classes; c++) {
        row[c] -= logsum;
    }
}

static int to_dilated_log_probs(const float *logits, int frames, int classes,
                                int blank_index, float **out,
                                char *err, size_t err_len) {
    size_t n = (size_t)frames * (size_t)classes;
    float *lp = (float *)dc_malloc(n * sizeof(float), err, err_len);
    float *dilated = (float *)dc_malloc(n * sizeof(float), err, err_len);
    if (lp == NULL || dilated == NULL) {
        free(lp);
        free(dilated);
        return -1;
    }
    memcpy(lp, logits, n * sizeof(float));
    for (int f = 0; f < frames; f++) {
        log_softmax_row(lp + (size_t)f * classes, classes);
    }
    for (int f = 0; f < frames; f++) {
        int first = f - STITCH_DILATION_FRAMES;
        int last = f + STITCH_DILATION_FRAMES;
        if (first < 0) first = 0;
        if (last >= frames) last = frames - 1;
        for (int c = 0; c < classes; c++) {
            float value = lp[(size_t)f * classes + c];
            if (c != blank_index) {
                for (int other = first; other <= last; other++) {
                    float v = lp[(size_t)other * classes + c];
                    if (v > value) value = v;
                }
            }
            dilated[(size_t)f * classes + c] = value;
        }
        log_softmax_row(dilated + (size_t)f * classes, classes);
    }
    free(lp);
    *out = dilated;
    return 0;
}

int dc_stitcher_add_window(DcStitcher *s, int start_frame,
                           const float *logits, int frames, int is_final,
                           char *err, size_t err_len) {
    if (frames <= 0) {
        if (is_final) {
            s->frozen_end = s->covered_end;
        }
        return 0;
    }
    int end_frame = start_frame + frames;
    if (ensure_rows(s, end_frame, err, err_len) != 0) {
        return -1;
    }
    float *log_probs = NULL;
    if (to_dilated_log_probs(logits, frames, s->class_count, s->blank_index,
                             &log_probs, err, err_len) != 0) {
        return -1;
    }
    int first_frame = s->frozen_end - start_frame;
    if (first_frame < 0) first_frame = 0;
    for (int f = first_frame; f < frames; f++) {
        double left_seconds = (start_frame == 0)
                                  ? INFINITY
                                  : (double)f / s->frames_per_second;
        double right_seconds = is_final
                                   ? INFINITY
                                   : (double)(frames - 1 - f) / s->frames_per_second;
        double left = smoothstep(left_seconds / STITCH_LEFT_RAMP_SECONDS);
        double right = smoothstep(right_seconds / STITCH_RIGHT_RAMP_SECONDS);
        float weight = (float)(left * right);
        if (weight < MIN_VIEW_WEIGHT) weight = MIN_VIEW_WEIGHT;
        int row = start_frame + f - s->row_base;
        float *sum = s->sums + (size_t)row * (size_t)s->class_count;
        const float *lp = log_probs + (size_t)f * (size_t)s->class_count;
        for (int c = 0; c < s->class_count; c++) {
            sum[c] += weight * lp[c];
        }
        s->weights[row] += weight;
    }
    free(log_probs);
    if (end_frame > s->covered_end) s->covered_end = end_frame;
    if (is_final) {
        s->frozen_end = s->covered_end;
    } else {
        int candidate = end_frame - s->freeze_guard_frames;
        if (candidate > s->frozen_end) s->frozen_end = candidate;
    }
    return 0;
}

static float *read_scores(const DcStitcher *s, int start_frame, int end_frame,
                          char *err, size_t err_len) {
    int frames = end_frame - start_frame;
    float *scores = (float *)dc_malloc((size_t)frames * (size_t)s->class_count *
                                       sizeof(float), err, err_len);
    if (scores == NULL) {
        return NULL;
    }
    for (int f = 0; f < frames; f++) {
        int row = start_frame + f - s->row_base;
        float *out = scores + (size_t)f * (size_t)s->class_count;
        float weight = 0.0f;
        if (row >= 0 && row < s->rows_cap) {
            weight = s->weights[row];
        }
        if (!(weight > 0.0f)) {
            for (int c = 0; c < s->class_count; c++) {
                out[c] = UNCOVERED_LOG_PROB;
            }
            out[s->blank_index] = 0.0f;
            continue;
        }
        const float *sum = s->sums + (size_t)row * (size_t)s->class_count;
        for (int c = 0; c < s->class_count; c++) {
            out[c] = sum[c] / weight;
        }
    }
    return scores;
}

int dc_stitcher_take(DcStitcher *s, int is_final,
                     DcLaneText *committed, DcLaneText *pending,
                     char *err, size_t err_len) {
    memset(committed, 0, sizeof(*committed));
    memset(pending, 0, sizeof(*pending));
    int start_frame = s->committed_end;
    if (s->covered_end - start_frame <= 0) {
        pending->text = (char *)dc_malloc(1, err, err_len);
        if (pending->text != NULL) pending->text[0] = '\0';
        return pending->text == NULL ? -1 : 0;
    }

    int frames = s->covered_end - start_frame;
    float *scores = read_scores(s, start_frame, s->covered_end, err, err_len);
    if (scores == NULL) {
        return -1;
    }
    int starts_word = (!s->has_committed_text || s->previous_symbol == DC_SYM_SPACE);
    DcSpans spans;
    int *argmax = NULL;
    if (dc_decode_ctc_greedy(scores, frames, s->class_count, s->chars,
                             s->n_chars, s->blank_index, s->space_index,
                             s->word_boundary_frames, s->previous_symbol,
                             s->blank_frames, &spans, &argmax,
                             err, err_len) != 0) {
        free(scores);
        return -1;
    }
    free(scores);
    for (int i = 0; i < spans.n; i++) {
        spans.v[i].start_frame += start_frame;
        spans.v[i].end_frame += start_frame;
    }

    int commit_limit = is_final ? INT_MAX : s->frozen_end;
    int committed_count = 0;
    for (int i = 0; i < spans.n; i++) {
        if (spans.v[i].end_frame + 1 >= commit_limit) {
            break;
        }
        if (!dc_char_is_space(spans.v[i].ch)) {
            committed_count = i + 1;
        }
    }

    if (committed_count > 0) {
        DcSpans committed_spans;
        committed_spans.v = spans.v;
        committed_spans.n = committed_count;
        committed_spans.cap = committed_count;
        if (dc_lane_text(&committed_spans, starts_word, committed,
                         err, err_len) != 0) {
            free(argmax);
            dc_spans_free(&spans);
            return -1;
        }
        s->has_committed_text = 1;
        s->committed_end = spans.v[committed_count - 1].end_frame + 1;
        s->previous_symbol = DC_SYM_CHAR;
        s->blank_frames = 0;
    }

    int remaining_start = committed_count;
    int next_character = -1;
    for (int i = remaining_start; i < spans.n; i++) {
        if (!dc_char_is_space(spans.v[i].ch)) {
            next_character = spans.v[i].start_frame;
            break;
        }
    }
    int limit = is_final ? s->covered_end : s->frozen_end;
    int release_end = limit;
    if (next_character >= 0 && next_character < release_end) {
        release_end = next_character;
    }
    release_end -= 1;

    int previous_symbol = s->previous_symbol;
    int blank_frames = s->blank_frames;
    for (int frame = s->committed_end; frame < release_end; frame++) {
        if (argmax[frame - start_frame] == s->space_index) {
            previous_symbol = DC_SYM_SPACE;
            blank_frames = 0;
        } else {
            blank_frames++;
        }
    }
    if (release_end > s->committed_end) {
        s->previous_symbol = previous_symbol;
        s->blank_frames = blank_frames;
        s->committed_end = release_end;
    }
    drop_rows_before(s, s->committed_end);

    int pending_start = spans.n;
    for (int i = remaining_start; i < spans.n; i++) {
        if (spans.v[i].end_frame >= s->committed_end) {
            pending_start = i;
            break;
        }
    }
    DcSpans pending_spans;
    pending_spans.v = (pending_start < spans.n) ? spans.v + pending_start : NULL;
    pending_spans.n = spans.n - pending_start;
    pending_spans.cap = pending_spans.n;
    int prepend_pending = (!s->has_committed_text ||
                           s->previous_symbol == DC_SYM_SPACE);
    if (dc_lane_text(&pending_spans, prepend_pending, pending,
                     err, err_len) != 0) {
        free(argmax);
        dc_spans_free(&spans);
        dc_lane_text_free(committed);
        return -1;
    }

    free(argmax);
    dc_spans_free(&spans);
    return 0;
}

int dc_stitcher_context_start_frame(const DcStitcher *s) {
    int start = s->frozen_end - s->left_context_frames;
    return start > 0 ? start : 0;
}

int dc_stitcher_window_start_frame(const DcStitcher *s, int end_sample) {
    int context = dc_stitcher_context_start_frame(s);
    int from_samples = (int)ceil((double)(end_sample - s->max_segment_samples) /
                                 (double)s->hop_length);
    return from_samples > context ? from_samples : context;
}
