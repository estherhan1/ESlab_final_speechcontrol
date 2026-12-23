/*
 * kws_features.c : streaming log-mel front end (no external DSP library).
 *
 * Per frame: remove mean -> Hann window -> 512-pt FFT -> |X|^2 -> 40 mel bands -> logf(x + 1e-6)
 * Cost on Cortex-M4F @ 80 MHz: well under 1 ms per frame (one frame every 16 ms).
 */
/* Runs every 16 ms: keep it fast in CubeIDE Debug (-O0) builds as well (6.7 ms -> 1.6 ms). */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize ("O2")
#endif

#include "kws_features.h"
#include "kws_config.h"
#include "kws_mel_table.h"
#include <math.h>
#include <string.h>

#define PI_D 3.14159265358979323846

static float s_window[KWS_FFT_LEN];
static float s_cos[KWS_FFT_LEN / 2U];
static float s_sin[KWS_FFT_LEN / 2U];
static uint16_t s_bitrev[KWS_FFT_LEN];

static float s_hist[KWS_FFT_LEN];   /* last 512 samples, oldest first */
static uint32_t s_hops = 0;          /* hops pushed so far (saturates at 2) */

#if KWS_HIGHPASS
/* butter(2, 300 Hz, highpass, fs = 16 kHz), direct form II transposed,
 * same as training/audio_filter.py */
#define HP_B0 9.200661584e-01f
#define HP_B1 -1.840132317e+00f
#define HP_B2 9.200661584e-01f
#define HP_A1 -1.833732659e+00f
#define HP_A2 8.465319748e-01f
static float s_hp1 = 0.0f, s_hp2 = 0.0f;
#endif

static float s_re[KWS_FFT_LEN];
static float s_im[KWS_FFT_LEN];

void kws_features_init(void)
{
  for (uint32_t n = 0; n < KWS_FFT_LEN; n++)
  {
    s_window[n] = (float)(0.5 - 0.5 * cos(2.0 * PI_D * (double)n / (double)KWS_FFT_LEN));
  }
  for (uint32_t k = 0; k < KWS_FFT_LEN / 2U; k++)
  {
    s_cos[k] = (float)cos(2.0 * PI_D * (double)k / (double)KWS_FFT_LEN);
    s_sin[k] = (float)sin(2.0 * PI_D * (double)k / (double)KWS_FFT_LEN);
  }
  /* bit reversal for 9 bits (512) */
  for (uint32_t i = 0; i < KWS_FFT_LEN; i++)
  {
    uint32_t r = 0, v = i;
    for (uint32_t b = 0; b < 9U; b++)
    {
      r = (r << 1) | (v & 1U);
      v >>= 1;
    }
    s_bitrev[i] = (uint16_t)r;
  }
  memset(s_hist, 0, sizeof(s_hist));
  s_hops = 0;
#if KWS_HIGHPASS
  s_hp1 = 0.0f;
  s_hp2 = 0.0f;
#endif
}

/* In-place iterative radix-2 complex FFT on s_re/s_im (input already bit-reversed). */
static void fft512(void)
{
  for (uint32_t len = 2; len <= KWS_FFT_LEN; len <<= 1)
  {
    uint32_t half = len >> 1;
    uint32_t step = KWS_FFT_LEN / len;
    for (uint32_t i = 0; i < KWS_FFT_LEN; i += len)
    {
      for (uint32_t j = 0; j < half; j++)
      {
        float wr = s_cos[j * step];
        float wi = -s_sin[j * step];          /* e^{-j 2 pi k / N} */
        uint32_t a = i + j, b = a + half;
        float tr = s_re[b] * wr - s_im[b] * wi;
        float ti = s_re[b] * wi + s_im[b] * wr;
        s_re[b] = s_re[a] - tr;
        s_im[b] = s_im[a] - ti;
        s_re[a] += tr;
        s_im[a] += ti;
      }
    }
  }
}

void kws_features_frame(const float *frame, float *out_logmel)
{
  float mean = 0.0f;
  for (uint32_t n = 0; n < KWS_FFT_LEN; n++)
  {
    mean += frame[n];
  }
  mean /= (float)KWS_FFT_LEN;

  for (uint32_t n = 0; n < KWS_FFT_LEN; n++)
  {
    uint32_t r = s_bitrev[n];
    s_re[r] = (frame[n] - mean) * s_window[n];
    s_im[r] = 0.0f;
  }
  fft512();

  /* power spectrum, bins 0..256, stored back into s_re */
  for (uint32_t k = 0; k < KWS_N_BINS; k++)
  {
    s_re[k] = s_re[k] * s_re[k] + s_im[k] * s_im[k];
  }

  uint32_t w = 0;
  for (uint32_t m = 0; m < KWS_N_MEL; m++)
  {
    float acc = 0.0f;
    uint32_t s = kws_mel_start[m];
    for (uint32_t i = 0; i < kws_mel_len[m]; i++)
    {
      acc += s_re[s + i] * kws_mel_weights[w++];
    }
    out_logmel[m] = logf(acc + KWS_LOG_EPS);
  }
}

int kws_features_push(const float *samples, float *out_logmel)
{
  /* slide history left by one hop, append new hop */
  memmove(s_hist, &s_hist[KWS_HOP_LEN], (KWS_FFT_LEN - KWS_HOP_LEN) * sizeof(float));
  float *dst = &s_hist[KWS_FFT_LEN - KWS_HOP_LEN];
#if KWS_HIGHPASS
  for (uint32_t i = 0; i < KWS_HOP_LEN; i++)
  {
    float x = samples[i];
    float y = HP_B0 * x + s_hp1;
    s_hp1 = HP_B1 * x - HP_A1 * y + s_hp2;
    s_hp2 = HP_B2 * x - HP_A2 * y;
    dst[i] = y;
  }
#else
  memcpy(dst, samples, KWS_HOP_LEN * sizeof(float));
#endif
  if (s_hops < 2U)
  {
    s_hops++;
  }
  if (s_hops < 2U)
  {
    return 0;
  }
  kws_features_frame(s_hist, out_logmel);
  return 1;
}

int kws_features_push_dfsdm(const int32_t *pcm, float *out_logmel)
{
  static float tmp[KWS_HOP_LEN];
  for (uint32_t i = 0; i < KWS_HOP_LEN; i++)
  {
    tmp[i] = (float)(pcm[i] >> 8) * KWS_PCM_SCALE;
  }
  return kws_features_push(tmp, out_logmel);
}
