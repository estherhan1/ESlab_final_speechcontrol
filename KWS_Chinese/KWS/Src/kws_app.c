/*
 * kws_app.c : connects the audio DMA, the log-mel front end and the X-CUBE-AI network.
 *
 *  AudioTask (every 16 ms)                KwsTask (every 128 ms)
 *  -----------------------                ------------------------------------
 *  KWS_App_OnAudioHalf()                  copy 1.5 s window -> subtract mean
 *    256 samples -> 1 log-mel frame       -> ai_network_run()
 *    -> ring buffer [92][40]        ----> -> kws_post_update() -> KWS_OnCommand()
 *                                                                 + LED, printf
 *
 * The network runs in its own lower-priority thread, so a slow inference never
 * makes AudioTask miss a DMA half buffer.
 */
#include "kws_app.h"
#include "kws_config.h"
#include "kws_features.h"
#include "kws_post.h"
#include "kws_record.h"

#include "main.h"
#include "cmsis_os.h"
#include "network.h"
#include "network_data.h"

#include <stdio.h>
#include <string.h>

#define KWS_FLAG_RUN  0x01U

#if AI_NETWORK_OUT_1_SIZE != 10 || AI_NETWORK_IN_1_SIZE != 3680
#error "network does not match the Chinese 10-class, 92x40 model"
#endif

volatile uint32_t kwsInferCount    = 0;
volatile uint32_t kwsInferUs       = 0;
volatile uint32_t kwsLastScoreX100 = 0;
volatile uint32_t kwsLastCommand   = 0;

static const char *const s_cmd_name[KWS_N_CLASSES] = {
  "none", "mode_tuner", "mode_metronome", "mode_both", "faster_10",
  "slower_10", "start", "stop", "mute", "unmute"
};

__attribute__((weak)) void KWS_OnCommand(kws_cmd_t cmd)
{
  (void)cmd;   /* put your application code here, or define KWS_OnCommand() in another file */
}

/* ===================== state ===================== */

/* spectrogram ring buffer, written by AudioTask, read by KwsTask */
static float    s_ring[KWS_N_FRAMES][KWS_N_MEL];
static uint32_t s_ring_head   = 0;   /* next row to write */
static uint32_t s_ring_frames = 0;   /* frames written (saturates at KWS_N_FRAMES) */
static uint32_t s_since_infer = 0;
static uint32_t s_frame_no    = 0;   /* total frames, for the cooldown */

static kws_post_t s_post;            /* decision state (kws_post.c) */

/* X-CUBE-AI */
AI_ALIGNED(32) static ai_u8 s_activations[AI_NETWORK_DATA_ACTIVATIONS_SIZE];
#if !defined(AI_NETWORK_INPUTS_IN_ACTIVATIONS)
AI_ALIGNED(32) static float s_in[AI_NETWORK_IN_1_SIZE];
#endif
#if !defined(AI_NETWORK_OUTPUTS_IN_ACTIVATIONS)
AI_ALIGNED(32) static float s_out[AI_NETWORK_OUT_1_SIZE];
#endif
static ai_handle  s_net = AI_HANDLE_NULL;
static ai_buffer *s_ai_in;
static ai_buffer *s_ai_out;

/* inference thread, static allocation (no FreeRTOS heap) */
static void KWS_Task(void *argument);
static osThreadId_t s_kws_thread;
static uint64_t     s_kws_stack[1024 / 2];   /* 4 KB, 8-byte aligned */
static StaticTask_t s_kws_tcb;
static const osThreadAttr_t s_kws_attr = {
  .name       = "KwsTask",
  .cb_mem     = &s_kws_tcb,
  .cb_size    = sizeof(s_kws_tcb),
  .stack_mem  = s_kws_stack,
  .stack_size = sizeof(s_kws_stack),
  .priority   = osPriorityBelowNormal,       /* lower than AudioTask (Normal) */
};

/* ===================== helpers ===================== */

static void dwt_init(void)
{
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL  |= DWT_CTRL_CYCCNTENA_Msk;
}

/* LED1 = PA5. The board .ioc maps it to SPI1_SCK (unused here), so make it a plain output. */
static void leds_init(void)
{
  GPIO_InitTypeDef g = {0};
  g.Pin   = ARD_D13_Pin;
  g.Mode  = GPIO_MODE_OUTPUT_PP;
  g.Pull  = GPIO_NOPULL;
  g.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(ARD_D13_GPIO_Port, &g);
  HAL_GPIO_WritePin(ARD_D13_GPIO_Port, ARD_D13_Pin, GPIO_PIN_RESET);
}

/* both LEDs on while a detected command is shown */
static void leds_show(int on)
{
  GPIO_PinState st = on ? GPIO_PIN_SET : GPIO_PIN_RESET;
  HAL_GPIO_WritePin(ARD_D13_GPIO_Port, ARD_D13_Pin, st);
  HAL_GPIO_WritePin(LED2_GPIO_Port,    LED2_Pin,    st);
}

static void ai_init(void)
{
  ai_error err = ai_network_create_and_init(&s_net, (const ai_handle[]){ s_activations }, NULL);
  if (err.type != AI_ERROR_NONE)
  {
    printf("[KWS] ai_network_create_and_init failed: type=%d code=%d\r\n", err.type, err.code);
    Error_Handler();
  }
  s_ai_in  = ai_network_inputs_get(s_net, NULL);
  s_ai_out = ai_network_outputs_get(s_net, NULL);

  /* model must keep float32 input/output (train_kws.py exports it that way) */
  if (AI_BUFFER_FMT_GET_TYPE(s_ai_in[0].format)  != AI_BUFFER_FMT_TYPE_FLOAT ||
      AI_BUFFER_FMT_GET_TYPE(s_ai_out[0].format) != AI_BUFFER_FMT_TYPE_FLOAT)
  {
    printf("[KWS] model I/O is not float32\r\n");
    Error_Handler();
  }
#if !defined(AI_NETWORK_INPUTS_IN_ACTIVATIONS)
  s_ai_in[0].data = AI_HANDLE_PTR(s_in);
#endif
#if !defined(AI_NETWORK_OUTPUTS_IN_ACTIVATIONS)
  s_ai_out[0].data = AI_HANDLE_PTR(s_out);
#endif
}

/* copy the ring buffer (oldest frame first) into the input tensor and subtract the mean */
static uint32_t load_input(float *in)
{
  osKernelLock();   /* AudioTask must not write a row while we copy */
  uint32_t head = s_ring_head;
  uint32_t frame = s_frame_no;
  for (uint32_t f = 0; f < KWS_N_FRAMES; f++)
  {
    memcpy(&in[f * KWS_N_MEL], s_ring[(head + f) % KWS_N_FRAMES], KWS_N_MEL * sizeof(float));
  }
  osKernelUnlock();

  const uint32_t n = KWS_N_FRAMES * KWS_N_MEL;   /* same as features.normalize() */
  float mean = 0.0f;
  for (uint32_t i = 0; i < n; i++) { mean += in[i]; }
  mean /= (float)n;
  for (uint32_t i = 0; i < n; i++) { in[i] -= mean; }
  return frame;
}

/* ===================== public API ===================== */

void KWS_App_Init(void)
{
  kws_features_init();
  kws_post_init(&s_post);
  dwt_init();
  leds_init();

#if KWS_RECORD_MODE
  kws_record_init();
  return;           /* recording mode: no inference thread */
#endif

  s_kws_thread = osThreadNew(KWS_Task, NULL, &s_kws_attr);
  if (s_kws_thread == NULL)
  {
    Error_Handler();
  }
}

void KWS_App_OnAudioHalf(const int32_t *pcm_half)
{
#if KWS_RECORD_MODE
  kws_record_send(pcm_half);
  return;
#endif

  float row[KWS_N_MEL];
  if (!kws_features_push_dfsdm(pcm_half, row))
  {
    return;
  }

  osKernelLock();   /* KwsTask must not see a half-written row */
  memcpy(s_ring[s_ring_head], row, sizeof(row));
  s_ring_head = (s_ring_head + 1U) % KWS_N_FRAMES;
  s_frame_no++;
  if (s_ring_frames < KWS_N_FRAMES)
  {
    s_ring_frames++;
  }
  osKernelUnlock();

  if (s_ring_frames < KWS_N_FRAMES)
  {
    return;   /* wait until a full 1.5 s window exists */
  }
  if (++s_since_infer >= KWS_INFER_EVERY)
  {
    s_since_infer = 0;
    osThreadFlagsSet(s_kws_thread, KWS_FLAG_RUN);
  }
}

/* ===================== inference thread ===================== */

static void KWS_Task(void *argument)
{
  (void)argument;
  ai_init();
  printf("\r\n[KWS] ready. Chinese music commands, threshold=%lu%%\r\n",
         (unsigned long)(KWS_THRESHOLD * 100.0f + 0.5f));

#if KWS_STATUS_MS > 0
  uint32_t status_at = osKernelGetTickCount();
  float    peak = 0.0f;              /* best smoothed score since the last status line */
  uint32_t peak_cls = 0, max_us = 0;
#endif
  uint32_t led_off_at = 0;   /* tick when the LED should go off (0 = already off) */

  for (;;)
  {
    osThreadFlagsWait(KWS_FLAG_RUN, osFlagsWaitAny, osWaitForever);

    if (led_off_at != 0U && (int32_t)(osKernelGetTickCount() - led_off_at) >= 0)
    {
      leds_show(0);
      led_off_at = 0;
    }

    /* 1) input */
    uint32_t frame = load_input((float *)s_ai_in[0].data);

    /* 2) network */
    uint32_t t0 = DWT->CYCCNT;
    if (ai_network_run(s_net, s_ai_in, s_ai_out) != 1)
    {
      ai_error err = ai_network_get_error(s_net);
      printf("[KWS] run failed: type=%d code=%d\r\n", err.type, err.code);
      continue;
    }
    kwsInferUs = (DWT->CYCCNT - t0) / (SystemCoreClock / 1000000U);
    kwsInferCount++;

    /* 3) decision */
    float score;
    uint32_t best_cls;
    kws_cmd_t cmd = kws_post_update(&s_post, (const float *)s_ai_out[0].data, frame, &score, &best_cls);
    kwsLastScoreX100 = (uint32_t)(score * 100.0f);
#if KWS_STATUS_MS > 0
    if (score > peak)       { peak = score; peak_cls = best_cls; }
    if (kwsInferUs > max_us) { max_us = kwsInferUs; }
    if (osKernelGetTickCount() - status_at >= KWS_STATUS_MS)
    {
      printf("[KWS] . best %s %lu%%  infer max %lu us  runs %lu\r\n", s_cmd_name[peak_cls],
             (unsigned long)(peak * 100.0f), (unsigned long)max_us, (unsigned long)kwsInferCount);
      status_at = osKernelGetTickCount();
      peak = 0.0f; peak_cls = 0; max_us = 0;
    }
#endif
    if (cmd == KWS_CMD_NONE)
    {
      continue;
    }

    /* 4) output */
    kwsLastCommand = (uint32_t)cmd;
    leds_show(1);
    led_off_at = osKernelGetTickCount() + KWS_LED_ON_MS;
    if (led_off_at == 0U) { led_off_at = 1U; }
    printf("[KWS] %s (p=%lu%%)  [infer %lu us]\r\n",
           s_cmd_name[cmd], (unsigned long)kwsLastScoreX100, (unsigned long)kwsInferUs);
    KWS_OnCommand(cmd);
  }
}
