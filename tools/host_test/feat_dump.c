/* Host test: stream float32 audio (stdin) through kws_features_push, dump frames (stdout). */
#include <stdio.h>
#include "kws_features.h"   /* build with -I../../KWS_UpDown/KWS/Inc */
int main(void)
{
  float hop[KWS_HOP_LEN], row[KWS_N_MEL];
  kws_features_init();
  while (fread(hop, sizeof(float), KWS_HOP_LEN, stdin) == KWS_HOP_LEN)
    if (kws_features_push(hop, row)) fwrite(row, sizeof(float), KWS_N_MEL, stdout);
  return 0;
}
