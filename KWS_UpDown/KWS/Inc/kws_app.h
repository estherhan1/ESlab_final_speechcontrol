/*
 * kws_app.h : "up" / "down" keyword spotting on top of the Mic_RTOS_Lab DMA stream.
 *
 * Usage in main.c:
 *   USER CODE BEGIN RTOS_THREADS :  KWS_App_Init();
 *   AudioTask, for each finished DMA half: KWS_App_OnAudioHalf(&PCM_Buffer[h * 256]);
 */
#ifndef KWS_APP_H
#define KWS_APP_H

#include <stdint.h>

/* The maintained number. Add it to Live Expressions in the debugger. */
extern volatile int32_t  kwsValue;
extern volatile uint32_t kwsInferCount;   /* inferences run so far          */
extern volatile uint32_t kwsInferUs;      /* last inference time, microseconds */
extern volatile uint32_t kwsLastScoreX100;/* last smoothed up/down score x100 */

/* Creates the inference thread (static memory, no FreeRTOS heap needed). Call before osKernelStart(). */
void KWS_App_Init(void);

/* Call from AudioTask with 256 fresh DFSDM samples. Fast (< 1 ms), safe at 16 ms period. */
void KWS_App_OnAudioHalf(const int32_t *pcm_half);

#endif /* KWS_APP_H */
