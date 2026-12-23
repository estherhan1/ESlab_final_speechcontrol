/*
 * kws_config.h : all tunable settings of the Chinese command spotter, in one place.
 * Decision logic must match events() in tools/host_test/eval_chinese_stream.py.
 */
#ifndef KWS_CONFIG_H
#define KWS_CONFIG_H

/* ---------- detection ---------- */
#define KWS_THRESHOLD       0.95f  /* smoothed probability needed to fire. Higher = fewer false triggers, more misses */
#define KWS_SMOOTH_N        3      /* average the last 3 inferences */
#define KWS_DECISION_FRAMES 32U    /* after crossing the threshold, wait 32 x 16 ms = 0.5 s and take the best command,
                                      so 快十拍 is not decided from its first syllables. 0 = fire at once */
#define KWS_HOLD_SCORE      0.9f   /* a command must also stay confident: this many of the last 8 inferences
                                      must score above KWS_HOLD_SCORE. Higher = fewer false triggers, more misses.
          none, tuner, metronome, both, faster, slower, start, stop, mute, unmute */
#define KWS_HOLD_COUNTS   { 0U,    4U,        4U,   4U,     4U,     4U,    5U,   4U,   6U,     4U }
#define KWS_COOLDOWN_FRAMES 175U   /* ignore 175 frames x 16 ms = 2.8 s, counted from the threshold crossing */

/* ---------- front end ---------- */
#define KWS_HIGHPASS        1      /* 300 Hz 2nd-order high-pass; the Chinese model was trained with it */

/* ---------- scheduling / output ---------- */
#define KWS_INFER_EVERY     8U     /* run the network every 8 new frames (128 ms) */
#define KWS_LED_ON_MS       800U
#define KWS_STATUS_MS       2000U  /* print best score and inference time this often; 0 = off */

/* ---------- recording mode ----------
 * 1 = do not run the network; stream raw audio over USART1 at 921600 baud
 * for training/record_board.py (see kws_record.c). */
#ifndef KWS_RECORD_MODE
#define KWS_RECORD_MODE     0
#endif

#endif /* KWS_CONFIG_H */
