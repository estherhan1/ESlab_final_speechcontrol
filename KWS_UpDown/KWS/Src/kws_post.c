/*
 * kws_post.c : decide when a word counts.
 *   1) average the last KWS_SMOOTH_N network outputs
 *   2) energy gate: loudest frames >= KWS_GATE_DB above the tracked noise floor
 *   3) fire if score >= threshold, then cooldown + re-arm so one word counts once
 */
#include "kws_post.h"
#include <string.h>
#include <math.h>

void kws_post_init(kws_post_t *p, float threshold)
{
  memset(p, 0, sizeof(*p));
  p->threshold = threshold;
  p->armed = 1U;
}

void kws_post_frame(kws_post_t *p, const float *logmel, uint32_t n_mel)
{
  /* frame energy = log(sum of mel powers), computed stably */
  float mx = logmel[0];
  for (uint32_t i = 1; i < n_mel; i++) { if (logmel[i] > mx) { mx = logmel[i]; } }
  float acc = 0.0f;
  for (uint32_t i = 0; i < n_mel; i++) { acc += expf(logmel[i] - mx); }
  float e = mx + logf(acc);

  if (p->e_count == 0U)
  {
    p->floor = e;
  }
  else
  {
    float rate = (p->n_seen < KWS_FLOOR_WARMUP) ? KWS_FLOOR_WARM_RATE
               : ((e < p->floor) ? KWS_FLOOR_DOWN : KWS_FLOOR_UP);
    p->floor += rate * (e - p->floor);
  }
  if (p->n_seen < KWS_FLOOR_WARMUP) { p->n_seen++; }
  p->e_ring[p->e_head] = e;
  p->e_head = (p->e_head + 1U) % KWS_E_FRAMES;
  if (p->e_count < KWS_E_FRAMES) { p->e_count++; }
}

/* mean of the 3 loudest frames in the window, minus the floor, in dB */
static float window_margin_db(const kws_post_t *p)
{
  float t0 = -1e30f, t1 = -1e30f, t2 = -1e30f;
  for (uint32_t i = 0; i < p->e_count; i++)
  {
    float v = p->e_ring[i];
    if (v > t0)      { t2 = t1; t1 = t0; t0 = v; }
    else if (v > t1) { t2 = t1; t1 = v; }
    else if (v > t2) { t2 = v; }
  }
  if (p->e_count < 3U) { return 0.0f; }
  return 4.3429448f * ((t0 + t1 + t2) / 3.0f - p->floor);   /* 10/ln(10) */
}

int kws_post_update(kws_post_t *p, const float *probs, float *score)
{
  memcpy(p->hist[p->count % KWS_SMOOTH_N], probs, sizeof(float) * KWS_N_CLASSES);
  p->count++;

  float avg[KWS_N_CLASSES] = {0};
  uint32_t n = (p->count < KWS_SMOOTH_N) ? p->count : KWS_SMOOTH_N;
  for (uint32_t i = 0; i < n; i++)
  {
    for (uint32_t c = 0; c < KWS_N_CLASSES; c++)
    {
      avg[c] += p->hist[i][c];
    }
  }
  for (uint32_t c = 0; c < KWS_N_CLASSES; c++)
  {
    avg[c] /= (float)n;
  }

  int   cls  = (avg[KWS_CLASS_UP] >= avg[KWS_CLASS_DOWN]) ? KWS_CLASS_UP : KWS_CLASS_DOWN;
  float best = avg[cls];
  if (score != 0)
  {
    *score = best;
  }

  if (p->cooldown > 0U)
  {
    p->cooldown--;
    return 0;
  }
  if (p->count < KWS_SMOOTH_N)
  {
    return 0;   /* not enough history yet (start-up, or right after a detection) */
  }
  p->margin_db = window_margin_db(p);
  if (p->margin_db < KWS_GATE_DB)
  {
    best = 0.0f;   /* only background noise in the window: never fire, and allow re-arm */
  }
  /* hysteresis: the word may still be partly inside the 1 s window after the
   * cooldown; only re-arm once the score has really dropped */
  if (!p->armed)
  {
    if (best < KWS_REARM)
    {
      p->armed = 1U;
    }
    return 0;
  }
  if (best < p->threshold)
  {
    return 0;
  }

  /* fire, then clear history so the same word is not counted twice */
  p->cooldown = KWS_COOLDOWN;
  p->armed = 0U;
  memset(p->hist, 0, sizeof(p->hist));
  p->count = 0;
  if (cls == KWS_CLASS_UP)
  {
    p->value++;
    return 1;
  }
  p->value--;
  return -1;
}
