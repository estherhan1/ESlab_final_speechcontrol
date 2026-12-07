/*
 * kws_record.h : recording mode (KWS_RECORD_MODE = 1 in kws_config.h).
 * Streams raw microphone audio to the PC for collecting training data.
 */
#ifndef KWS_RECORD_H
#define KWS_RECORD_H

#include <stdint.h>

/* Switch USART1 to 921600 baud. */
void kws_record_init(void);

/* Send one half buffer as  0xA5 0x5A + 256 x int16 (little endian), int16 = (pcm >> 8) >> 3. */
void kws_record_send(const int32_t *pcm_half);

#endif /* KWS_RECORD_H */
