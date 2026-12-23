/*
 * kws_post.h : turn per-window class probabilities into command events.
 * Pure C, no RTOS / no X-CUBE-AI, so it can be unit-tested on a PC.
 */
#ifndef KWS_POST_H
#define KWS_POST_H

#include <stdint.h>
#include "kws_config.h"

/* Class order must match LABELS in training/train_chinese.py */
typedef enum
{
  KWS_CMD_NONE = 0,        /* "unknown" class: no command */
  KWS_CMD_MODE_TUNER,
  KWS_CMD_MODE_METRONOME,
  KWS_CMD_MODE_BOTH,
  KWS_CMD_FASTER_10,
  KWS_CMD_SLOWER_10,
  KWS_CMD_START,
  KWS_CMD_STOP,
  KWS_CMD_MUTE,            /* 閉嘴 (靜音 is trained as not a command) */
  KWS_CMD_UNMUTE,
  KWS_N_CLASSES
} kws_cmd_t;

typedef struct
{
  float    hist[KWS_SMOOTH_N][KWS_N_CLASSES];
  uint32_t head;
  uint32_t fired;          /* 1 once a command has fired */
  uint32_t last_fire;      /* frame number where the last command crossed the threshold */
  uint32_t pending;        /* best command so far while waiting to decide; 0 = not waiting */
  uint32_t pending_frame;  /* frame number of the threshold crossing */
  float    pending_score;
  uint8_t  hot[KWS_N_CLASSES]; /* last 8 inferences, 1 bit each: score > KWS_HOLD_SCORE */
} kws_post_t;

void kws_post_init(kws_post_t *p);

/*
 * Feed one probability vector and the number of the newest frame in its window.
 * Returns the detected command or KWS_CMD_NONE. *score and
 * *best_cls (may be NULL) receive the best command's smoothed probability and class,
 * even when nothing fires.
 */
kws_cmd_t kws_post_update(kws_post_t *p, const float *probs, uint32_t frame,
                          float *score, uint32_t *best_cls);

#endif /* KWS_POST_H */
