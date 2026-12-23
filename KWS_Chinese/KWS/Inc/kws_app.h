/*
 * kws_app.h : Chinese music-command spotting on top of the Mic_RTOS_Lab DMA stream.
 *
 * Usage in main.c:
 *   USER CODE BEGIN RTOS_THREADS :  KWS_App_Init();
 *   AudioTask, per DMA half      :  KWS_App_OnAudioHalf(&PCM_Buffer[half * 256]);
 */
#ifndef KWS_APP_H
#define KWS_APP_H

#include <stdint.h>
#include "kws_post.h"

extern volatile uint32_t kwsInferCount;    /* inferences run so far               */
extern volatile uint32_t kwsInferUs;       /* last inference time, microseconds   */
extern volatile uint32_t kwsLastScoreX100; /* last smoothed command score x100    */
extern volatile uint32_t kwsLastCommand;   /* last detected kws_cmd_t             */

/* Called from KwsTask for every detected command. Empty by default (weak):
 * define your own KWS_OnCommand() anywhere to drive the tuner / metronome. */
void KWS_OnCommand(kws_cmd_t cmd);

/* Creates the inference thread (static memory). Call before osKernelStart(). */
void KWS_App_Init(void);

/* Feed one DMA half buffer (256 DFSDM words). Call from AudioTask, never from an ISR. */
void KWS_App_OnAudioHalf(const int32_t *pcm_half);

#endif /* KWS_APP_H */
