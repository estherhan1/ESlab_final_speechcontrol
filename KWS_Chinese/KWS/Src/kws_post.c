/*
 * kws_post.c : decide when a command counts.
 *   1) average the last KWS_SMOOTH_N network outputs (missing history counts as 0)
 *   2) when the best command >= KWS_THRESHOLD and the cooldown is over, start waiting
 *   3) KWS_DECISION_FRAMES later, take the command with the highest score seen meanwhile
 *   4) fire once it has been confident in enough of the last 8 inferences (KWS_HOLD_COUNTS);
 *      give up if its average falls below the threshold first
 */
#include "kws_post.h"
#include <string.h>

static const uint8_t s_hold[KWS_N_CLASSES] = KWS_HOLD_COUNTS;

static uint32_t hot_count(uint8_t bits)
{
  uint32_t n = 0;
  for (; bits != 0U; bits &= (uint8_t)(bits - 1U)) { n++; }
  return n;
}

void kws_post_init(kws_post_t *p)
{
  memset(p, 0, sizeof(*p));
}

kws_cmd_t kws_post_update(kws_post_t *p, const float *probs, uint32_t frame,
                          float *score, uint32_t *best_cls)
{
  memcpy(p->hist[p->head], probs, sizeof(p->hist[0]));
  p->head = (p->head + 1U) % KWS_SMOOTH_N;

  uint32_t cls = 1;
  float best = -1.0f;
  float avg[KWS_N_CLASSES] = {0};
  for (uint32_t c = 1; c < KWS_N_CLASSES; c++)
  {
    float sum = 0.0f;
    for (uint32_t i = 0; i < KWS_SMOOTH_N; i++) { sum += p->hist[i][c]; }
    sum /= (float)KWS_SMOOTH_N;
    avg[c] = sum;
    p->hot[c] = (uint8_t)((p->hot[c] << 1) | (probs[c] > KWS_HOLD_SCORE ? 1U : 0U));
    if (sum > best) { best = sum; cls = c; }
  }
  if (score != 0) { *score = best; }
  if (best_cls != 0) { *best_cls = cls; }

  if (p->pending == 0U)
  {
    if (p->fired && (uint32_t)(frame - p->last_fire) < KWS_COOLDOWN_FRAMES)
    {
      return KWS_CMD_NONE;
    }
    if (best < KWS_THRESHOLD)
    {
      return KWS_CMD_NONE;
    }
    p->pending = cls;
    p->pending_frame = frame;
    p->pending_score = best;
  }
  else if (best > p->pending_score)
  {
    p->pending = cls;
    p->pending_score = best;
  }
  if ((uint32_t)(frame - p->pending_frame) < KWS_DECISION_FRAMES)
  {
    return KWS_CMD_NONE;
  }
  kws_cmd_t cmd = (kws_cmd_t)p->pending;
  if (hot_count(p->hot[cmd]) < s_hold[cmd])
  {
    if (avg[cmd] < KWS_THRESHOLD) { p->pending = 0U; }
    return KWS_CMD_NONE;
  }
  if (score != 0) { *score = p->pending_score; }
  if (best_cls != 0) { *best_cls = p->pending; }
  p->fired = 1U;
  p->last_fire = p->pending_frame;
  p->pending = 0U;
  memset(p->hist, 0, sizeof(p->hist));
  return cmd;
}
