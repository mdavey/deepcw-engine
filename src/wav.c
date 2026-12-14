#include "wav.h"
#include "util.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int32_t rd_i32(const uint8_t *p) {
    return (int32_t)rd_u32(p);
}

static int16_t rd_i16(const uint8_t *p) {
    return (int16_t)rd_u16(p);
}

static int seek_to(FILE *f, size_t offset) {
    if (offset > (size_t)LONG_MAX) {
        return -1;
    }
    return fseek(f, (long)offset, SEEK_SET);
}

int dc_wav_open(const char *path, DcWavReader *reader,
                char *err, size_t err_len) {
    memset(reader, 0, sizeof(*reader));
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        dc_set_error(err, err_len, "cannot open WAV file '%s'", path);
        return -1;
    }
    reader->file = f;

    uint8_t header[12];
    if (fread(header, 1, sizeof(header), f) != sizeof(header)) {
        dc_set_error(err, err_len, "'%s' is too short to be a WAV file", path);
        goto fail;
    }
    if (memcmp(header, "RIFF", 4) != 0 || memcmp(header + 8, "WAVE", 4) != 0) {
        dc_set_error(err, err_len, "'%s' is not a RIFF/WAVE file", path);
        goto fail;
    }

    int have_fmt = 0;
    int have_data = 0;
    uint16_t audio_format = 0;
    for (;;) {
        uint8_t ch[8];
        size_t got = fread(ch, 1, sizeof(ch), f);
        if (got == 0) {
            break;
        }
        if (got != sizeof(ch)) {
            dc_set_error(err, err_len, "truncated WAV chunk header");
            goto fail;
        }
        uint32_t chunk_size = rd_u32(ch + 4);
        long data_pos = ftell(f);
        if (data_pos < 0) {
            dc_set_error(err, err_len, "cannot tell WAV position");
            goto fail;
        }
        if (memcmp(ch, "fmt ", 4) == 0) {
            if (chunk_size < 16) {
                dc_set_error(err, err_len, "WAV fmt chunk is too small");
                goto fail;
            }
            uint8_t fmt[16];
            if (fread(fmt, 1, sizeof(fmt), f) != sizeof(fmt)) {
                dc_set_error(err, err_len, "truncated WAV fmt chunk");
                goto fail;
            }
            audio_format = rd_u16(fmt);
            reader->channels = (int)rd_u16(fmt + 2);
            reader->sample_rate = (int)rd_u32(fmt + 4);
            reader->bits_per_sample = (int)rd_u16(fmt + 14);
            have_fmt = 1;
            if (chunk_size > 16) {
                if (seek_to(f, (size_t)data_pos + chunk_size + (chunk_size & 1u)) != 0) {
                    dc_set_error(err, err_len, "cannot skip WAV fmt padding");
                    goto fail;
                }
            }
        } else if (memcmp(ch, "data", 4) == 0) {
            reader->data_offset = (size_t)data_pos;
            reader->data_size = chunk_size;
            have_data = 1;
            if (seek_to(f, (size_t)data_pos + chunk_size + (chunk_size & 1u)) != 0) {
                dc_set_error(err, err_len, "cannot skip WAV data chunk");
                goto fail;
            }
        } else {
            if (seek_to(f, (size_t)data_pos + chunk_size + (chunk_size & 1u)) != 0) {
                dc_set_error(err, err_len, "cannot skip WAV chunk");
                goto fail;
            }
        }
    }

    if (!have_fmt || !have_data) {
        dc_set_error(err, err_len, "WAV file is missing fmt or data chunk");
        goto fail;
    }
    if (audio_format != 1) {
        dc_set_error(err, err_len, "only PCM WAV is supported (format %u)", audio_format);
        goto fail;
    }
    if (reader->channels <= 0 || reader->sample_rate <= 0) {
        dc_set_error(err, err_len, "WAV has invalid channel count or sample rate");
        goto fail;
    }
    if (reader->bits_per_sample != 8 && reader->bits_per_sample != 16 &&
        reader->bits_per_sample != 32) {
        dc_set_error(err, err_len, "unsupported WAV bit depth %d",
                     reader->bits_per_sample);
        goto fail;
    }
    reader->bytes_per_sample = (size_t)reader->bits_per_sample / 8u;
    reader->bytes_per_frame = reader->bytes_per_sample * (size_t)reader->channels;
    if (reader->bytes_per_frame == 0) {
        dc_set_error(err, err_len, "WAV has an invalid frame size");
        goto fail;
    }
    reader->remaining_frames = reader->data_size / reader->bytes_per_frame;
    if (seek_to(f, reader->data_offset) != 0) {
        dc_set_error(err, err_len, "cannot seek to WAV data");
        goto fail;
    }
    return 0;

fail:
    fclose(f);
    memset(reader, 0, sizeof(*reader));
    return -1;
}

void dc_wav_close(DcWavReader *reader) {
    if (reader->file != NULL) {
        fclose(reader->file);
    }
    memset(reader, 0, sizeof(*reader));
}

int dc_wav_read_frames(DcWavReader *reader, float *mono, size_t max_frames,
                       size_t *frames_read, char *err, size_t err_len) {
    *frames_read = 0;
    if (max_frames == 0 || reader->remaining_frames == 0) {
        return 0;
    }
    if (max_frames > reader->remaining_frames) {
        max_frames = reader->remaining_frames;
    }
    size_t raw_bytes = max_frames * reader->bytes_per_frame;
    uint8_t *raw = (uint8_t *)dc_malloc(raw_bytes, err, err_len);
    if (raw == NULL) {
        return -1;
    }
    size_t got = fread(raw, 1, raw_bytes, reader->file);
    if (got % reader->bytes_per_frame != 0) {
        dc_set_error(err, err_len, "WAV data ends in the middle of a frame");
        free(raw);
        return -1;
    }
    size_t frames = got / reader->bytes_per_frame;
    int channels = reader->channels;
    size_t bps = reader->bytes_per_sample;
    for (size_t i = 0; i < frames; i++) {
        float sum = 0.0f;
        const uint8_t *fp = raw + i * reader->bytes_per_frame;
        for (int c = 0; c < channels; c++) {
            const uint8_t *sp = fp + (size_t)c * bps;
            float value = 0.0f;
            if (reader->bits_per_sample == 8) {
                value = ((float)sp[0] - 128.0f) / 128.0f;
            } else if (reader->bits_per_sample == 16) {
                value = (float)rd_i16(sp) / 32768.0f;
            } else {
                value = (float)rd_i32(sp) / 2147483648.0f;
            }
            sum += value;
        }
        mono[i] = sum / (float)channels;
    }
    free(raw);
    reader->remaining_frames -= frames;
    *frames_read = frames;
    return 0;
}
