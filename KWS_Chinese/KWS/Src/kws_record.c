/*
 * kws_record.c : recording mode. Record on the PC with training/record_board.py.
 */
#include "kws_record.h"
#include "kws_features.h"
#include "main.h"

#define KWS_RECORD_BAUD   921600U
#define KWS_RECORD_SHIFT  3U        /* (pcm >> 8) >> 3 keeps the 24-bit samples inside int16 */

extern UART_HandleTypeDef huart1;

void kws_record_init(void)
{
  huart1.Init.BaudRate = KWS_RECORD_BAUD;
  if (HAL_UART_Init(&huart1) != HAL_OK)
  {
    Error_Handler();
  }
}

void kws_record_send(const int32_t *pcm_half)
{
  static uint8_t pkt[2U + 2U * KWS_HOP_LEN];
  pkt[0] = 0xA5U;
  pkt[1] = 0x5AU;
  for (uint32_t i = 0; i < KWS_HOP_LEN; i++)
  {
    int32_t v = (pcm_half[i] >> 8) >> KWS_RECORD_SHIFT;
    if (v > 32767)  { v = 32767; }
    if (v < -32768) { v = -32768; }
    pkt[2U + 2U * i]      = (uint8_t)(v & 0xFF);
    pkt[2U + 2U * i + 1U] = (uint8_t)((v >> 8) & 0xFF);
  }
  HAL_UART_Transmit(&huart1, pkt, sizeof(pkt), 20);   /* ~5.6 ms at 921600 baud */
}
