#ifndef DC_WAV_H
#define DC_WAV_H

#include <stddef.h>
#include <stdio.h>

typedef struct {
    FILE *file;
    int channels;
    int bits_per_sample;
    int sample_rate;
    size_t data_offset;
    size_t data_size;
    size_t bytes_per_sample;
    size_t bytes_per_frame;
    size_t remaining_frames;
} DcWavReader;

int dc_wav_open(const char *path, DcWavReader *reader,
                char *err, size_t err_len);
void dc_wav_close(DcWavReader *reader);

/*
 * Read up to max_frames frames, downmix to mono float in [-1, 1].
 * Returns the number of frames read in *frames_read.
 */
int dc_wav_read_frames(DcWavReader *reader, float *mono, size_t max_frames,
                       size_t *frames_read, char *err, size_t err_len);

#endif
