/* Host-only helpers so Python (ctypes) can use kws_post without mirroring the struct. */
#include "kws_post.h"   /* build with -I../../KWS_UpDown/KWS/Inc */
unsigned kws_post_sizeof(void) { return (unsigned)sizeof(kws_post_t); }
int      kws_post_value(const kws_post_t *p) { return p->value; }
float    kws_post_margin(const kws_post_t *p) { return p->margin_db; }
