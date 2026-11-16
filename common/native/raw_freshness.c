/* Final raw hand-off guard. GstQueue bounds pending buffers, but cannot
 * retire a buffer already blocked inside a converter/pool or sink pad.
 * Public opaque pad APIs; public Buffer.pts offset supplied/validated by GI.
 * No Python streaming callback, frame copy, timestamp rewrite or extra owner. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
typedef struct { pthread_mutex_t lock; unsigned refs,offset; uint64_t pts,arrival,bound,observed,passed,dropped; } Guard;
extern unsigned long gst_pad_add_probe(void *,unsigned,int (*)(void *,void *,void *),void *,void (*)(void *));
extern void *gst_pad_probe_info_get_buffer(void *);
static uint64_t now_ns(void) { struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec; }
static void release(void *data) { Guard *g=data;pthread_mutex_lock(&g->lock);int done=!--g->refs;pthread_mutex_unlock(&g->lock);if(done){pthread_mutex_destroy(&g->lock);free(g);} }
static uint64_t pts(Guard *g,void *b) { uint64_t p;memcpy(&p,(char *)b+g->offset,8);return p; }
static int observe(void *pad,void *info,void *data) {
 (void)pad;Guard *g=data;void *b=gst_pad_probe_info_get_buffer(info);if(!b)return 1;
 uint64_t p=pts(g,b),t=now_ns();pthread_mutex_lock(&g->lock);g->pts=p;g->arrival=t;g->observed++;pthread_mutex_unlock(&g->lock);return 1;
}
static int accept(void *pad,void *info,void *data) {
 (void)pad;Guard *g=data;void *b=gst_pad_probe_info_get_buffer(info);if(!b)return 1;
 uint64_t p=pts(g,b),t=now_ns();pthread_mutex_lock(&g->lock);
 int ok=g->arrival && p!=UINT64_MAX && g->pts!=UINT64_MAX && p<=g->pts && g->pts-p<=g->bound && t-g->arrival<=g->bound;
 if(ok)g->passed++;else g->dropped++;pthread_mutex_unlock(&g->lock);return ok?1:0;
}
void *idcs_raw_guard_attach(void *upstream,void *consumer,unsigned offset,uint64_t bound) {
 Guard *g=calloc(1,sizeof(*g));if(!g)return NULL;pthread_mutex_init(&g->lock,NULL);g->offset=offset;g->bound=bound;g->refs=3;
 if(!gst_pad_add_probe(upstream,16,observe,g,release)) { release(g);release(g);release(g);return NULL; }
 if(!gst_pad_add_probe(consumer,16,accept,g,release)) { release(g);release(g);return NULL; }
 return g;
}
void idcs_raw_guard_snapshot(void *data,uint64_t *values) { Guard *g=data;pthread_mutex_lock(&g->lock);values[0]=g->observed;values[1]=g->passed;values[2]=g->dropped;pthread_mutex_unlock(&g->lock); }
void idcs_raw_guard_unref(void *data) { release(data); }
