/*
 * kws_config.h : all tunable settings of the up/down keyword spotter, in one place.
 */
#ifndef KWS_CONFIG_H
#define KWS_CONFIG_H

/* ---------- detection ---------- */
#define KWS_THRESHOLD      0.60f   /* smoothed probability needed to fire. Higher = fewer false triggers, more misses */
#define KWS_GATE_DB        21.0f   /* loudest frames must be this many dB above background noise */
#define KWS_SMOOTH_N       3       /* average the last 3 inferences (~190 ms) */
#define KWS_COOLDOWN       15      /* ignore 15 inferences (~1 s) after a detection */
#define KWS_REARM          0.40f   /* after cooldown, wait until the score falls below this */

/* ---------- noise floor tracking (energy gate) ---------- */
#define KWS_FLOOR_DOWN     0.02f   /* floor follows quieter frames quickly ... */
#define KWS_FLOOR_UP       0.002f  /* ... and louder frames slowly */
#define KWS_FLOOR_WARMUP   125U    /* first 2 s: adapt fast in both directions */
#define KWS_FLOOR_WARM_RATE 0.05f

/* ---------- scheduling / output ---------- */
#define KWS_INFER_EVERY    4U      /* run the network every 4 new frames (64 ms) */
#define KWS_LED_ON_MS      800U    /* up -> LED1 (PA5), down -> LED2 (PB14) */

/* ---------- recording mode ----------
 * 1 = do not run the network; stream raw audio over USART1 at 921600 baud
 * for training/record_board.py (see kws_record.c). */
#ifndef KWS_RECORD_MODE
#define KWS_RECORD_MODE    0
#endif

#endif /* KWS_CONFIG_H */
