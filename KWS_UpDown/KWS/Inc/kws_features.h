/*
 * kws_features.h : streaming log-mel front end for keyword spotting.
 * Must match training/features.py exactly (same constants, same math).
 */
#ifndef KWS_FEATURES_H
#define KWS_FEATURES_H

#include <stdint.h>

#define KWS_SAMPLE_RATE   16000U
#define KWS_FFT_LEN       512U                 /* 32 ms frame                      */
#define KWS_HOP_LEN       256U                 /* 16 ms hop = one DMA half buffer  */
#define KWS_N_BINS        (KWS_FFT_LEN / 2U + 1U)
#define KWS_N_MEL         40U
#define KWS_N_FRAMES      61U                  /* (16000 - 512) / 256 + 1          */
#define KWS_LOG_EPS       1e-6f

/* DFSDM Sinc3, FOSR = 125: full scale = 125^3 = 1953125 (after >> 8). */
#define KWS_PCM_SCALE     (1.0f / 1953125.0f)

void kws_features_init(void);

/*
 * Push KWS_HOP_LEN new samples (float, roughly [-1, 1]).
 * When a full 512-sample frame is available, writes KWS_N_MEL log-mel values
 * to out_logmel and returns 1. Returns 0 for the very first hop (history not full yet).
 */
int kws_features_push(const float *samples, float *out_logmel);

/* Same as above but takes the raw DFSDM DMA words (24-bit data in bits 31..8). */
int kws_features_push_dfsdm(const int32_t *pcm, float *out_logmel);

/* One-shot helper: log-mel of exactly KWS_FFT_LEN samples (used for testing). */
void kws_features_frame(const float *frame, float *out_logmel);

#endif /* KWS_FEATURES_H */
