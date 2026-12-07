/*
 * kws_post.h : turn per-window class probabilities into up/down events.
 * Pure C, no RTOS / no X-CUBE-AI, so it can be unit-tested on a PC.
 */
#ifndef KWS_POST_H
#define KWS_POST_H

#include <stdint.h>
#include "kws_config.h"   /* thresholds, cooldown, gate */

/* Class order must match training/train_kws.py: LABELS = [silence, unknown, up, down] */
#define KWS_CLASS_SILENCE  0
#define KWS_CLASS_UNKNOWN  1
#define KWS_CLASS_UP       2
#define KWS_CLASS_DOWN     3
#define KWS_N_CLASSES      4

#define KWS_E_FRAMES       61     /* = KWS_N_FRAMES, frames in the 1 s window */

typedef struct
{
  float    hist[KWS_SMOOTH_N][KWS_N_CLASSES];
  uint32_t count;
  uint32_t cooldown;
  uint32_t armed;                 /* 1 = ready to fire; cleared on detection          */
  float    threshold;             /* smoothed probability needed to fire, e.g. 0.60 */
  int32_t  value;                 /* the maintained number: +1 for up, -1 for down  */
  float    e_ring[KWS_E_FRAMES];  /* frame energies of the current window (nats)    */
  uint32_t e_head;
  uint32_t e_count;
  float    floor;                 /* tracked noise floor (nats)                      */
  uint32_t n_seen;                /* frames seen (saturates), for floor warm-up      */
  float    margin_db;             /* last computed (loudest frames - floor), dB      */
} kws_post_t;

void kws_post_init(kws_post_t *p, float threshold);

/* Feed every log-mel frame (40 values) so the energy gate knows the loudness. */
void kws_post_frame(kws_post_t *p, const float *logmel, uint32_t n_mel);

/*
 * Feed one probability vector. Returns +1 (up detected), -1 (down detected) or 0.
 * On a detection p->value is updated. *score receives the smoothed probability.
 */
int  kws_post_update(kws_post_t *p, const float *probs, float *score);

#endif /* KWS_POST_H */
