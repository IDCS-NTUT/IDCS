/* Native complete-AU mailbox. Only opaque public Gst APIs are used.
 * No private ABI, Python data/event callback or payload rewrite. The public
 * GstEvent.type field offset comes from target GI metadata and is validated
 * against real events before installing callbacks; no struct layout is guessed.
 * Runtime-library declarations keep the offline build independent of dev headers.
 * All typedefs below are public scalar/opaque API types, checked by CPU fixtures.
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

typedef void GstPad;
typedef void GstObject;
typedef void GstBuffer;
typedef void GstBufferList;
typedef void GstEvent;
typedef void GstStructure;
typedef void GstCaps;
extern void *gst_pad_get_element_private(GstPad *);
extern void gst_pad_set_element_private(GstPad *, void *);
extern void gst_pad_set_chain_function_full(GstPad *, int (*)(GstPad *,GstObject *,GstBuffer *),void *,void (*)(void *));
extern void gst_pad_set_chain_list_function_full(GstPad *, int (*)(GstPad *,GstObject *,GstBufferList *),void *,void (*)(void *));
extern void *gst_mini_object_ref(void *);
extern void gst_mini_object_unref(void *);
extern size_t gst_buffer_get_size(GstBuffer *);
extern size_t gst_buffer_extract(GstBuffer *,size_t,void *,size_t);
extern unsigned gst_buffer_get_flags(GstBuffer *);
extern unsigned gst_buffer_list_length(GstBufferList *);
extern GstBuffer *gst_buffer_list_get(GstBufferList *,unsigned);
extern GstBufferList *gst_buffer_list_new(void);
extern void gst_buffer_list_insert(GstBufferList *,int,GstBuffer *);
extern int gst_pad_push(GstPad *,GstBuffer *);
extern int gst_pad_push_list(GstPad *,GstBufferList *);
extern int gst_pad_push_event(GstPad *,GstEvent *);
extern int gst_pad_start_task(GstPad *,void (*)(void *),void *,void (*)(void *));
extern int gst_pad_stop_task(GstPad *);
extern int gst_pad_pause_task(GstPad *);
extern GstStructure *gst_structure_from_string(const char *,char **);
extern GstEvent *gst_event_new_custom(int,GstStructure *);
extern GstEvent *gst_event_new_eos(void);
extern void gst_pad_set_event_function_full(GstPad *,int (*)(GstPad *,GstObject *,GstEvent *),void *,void (*)(void *));
extern void gst_event_parse_caps(GstEvent *,GstCaps **);
extern const GstStructure *gst_caps_get_structure(const GstCaps *,unsigned);
extern const char *gst_structure_get_name(const GstStructure *);
extern const char *gst_structure_get_string(const GstStructure *,const char *);

#define AGE_NS UINT64_C(75000000)
#define MAX_BYTES (2u*1024u*1024u)
#define MAX_PACKETS 4096u
#define KEY_MASK ((1u<<5)|(1u<<7)|(1u<<8))
enum { ADMITTED, OVERRUN, DELTA_DROP, EXPIRED, PARTIAL_BOUND, MALFORMED,
       DISCONT, MISSING_MARKER, KEYFRAMES, RESYNCS, REQUESTS, EMITTED,
       STREAM_BOUNDARY, INVALID_BUFFER, COUNTERS };

typedef struct {
    GstBuffer *buffers[MAX_PACKETS];
    unsigned count, nals, fu;
    size_t size;
    uint64_t started;
    uint32_t stamp, ssrc;
} Unit;
typedef struct {
    atomic_uint refs;
    pthread_mutex_t mutex;
    pthread_cond_t condition;
    GstPad *sink, *src; /* borrowed: callback/task references own this context */
    Unit *pending, *partial;
    GstEvent *events[16];
    unsigned events_count;
    uint64_t counts[COUNTERS];
    uint64_t last_request;
    int mode, active, flushing, eos, flow, waiting, request;
    int sequence, have_ssrc;
    uint32_t ssrc;
    unsigned flag_discont, flag_corrupted;
    int custom_upstream;
    unsigned event_type_offset;
    int flush_start_type,flush_stop_type,eos_type,caps_type;
    pthread_t feedback;
    int feedback_started;
} Queue;

static uint64_t now_ns(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static void unit_free(Unit *u) {
    if (!u) return;
    for (unsigned i=0;i<u->count;i++) gst_mini_object_unref(u->buffers[i]);
    free(u);
}
static void clear_units(Queue *q) {
    unit_free(q->pending);unit_free(q->partial);q->pending=q->partial=NULL;
}
static void loss(Queue *q,unsigned reason) {
    q->counts[reason]++;clear_units(q);q->waiting=1;q->request=1;
}
static void clear_events(Queue *q) {
    for (unsigned i=0;i<q->events_count;i++) gst_mini_object_unref(q->events[i]);
    q->events_count=0;
}
static void reset(Queue *q) {
    clear_units(q);clear_events(q);q->waiting=1;q->request=0;
    q->sequence=-1;q->have_ssrc=0;q->last_request=0;
}
static void *queue_ref(Queue *q) { atomic_fetch_add(&q->refs,1);return q; }
void idcs_queue_unref(void *data) {
    Queue *q=data;
    if (atomic_fetch_sub(&q->refs,1)!=1) return;
    clear_units(q);clear_events(q);
    pthread_cond_destroy(&q->condition);pthread_mutex_destroy(&q->mutex);free(q);
}
static void admit(Queue *q,Unit *u) {
    uint64_t now=now_ns();
    if (u->size>MAX_BYTES || now-u->started>AGE_NS) {
        loss(q,EXPIRED);unit_free(u);return;
    }
    if (q->pending) loss(q,OVERRUN);
    int key=(u->nals&KEY_MASK)==KEY_MASK;
    if (q->waiting && !key) {
        q->counts[DELTA_DROP]++;q->request=1;unit_free(u);return;
    }
    if (key) {
        q->counts[KEYFRAMES]++;
        if (q->waiting) q->counts[RESYNCS]++;
        q->waiting=0;q->request=0;
    }
    q->pending=u;q->counts[ADMITTED]++;
}
static uint16_t be16(const unsigned char *b) { return (uint16_t)((b[0]<<8)|b[1]); }
static uint32_t be32(const unsigned char *b) {
    return ((uint32_t)b[0]<<24)|((uint32_t)b[1]<<16)|((uint32_t)b[2]<<8)|b[3];
}
static int extract(GstBuffer *b,size_t offset,void *data,size_t length,size_t end) {
    return offset<=end && length<=end-offset && gst_buffer_extract(b,offset,data,length)==length;
}
/* Takes ownership of b. All callbacks hold only the short admission mutex. */
static void rtp(Queue *q,GstBuffer *b,size_t size,unsigned flags) {
    unsigned char h[12],x[4],n[3];
    size_t offset,end=size;
    if (!extract(b,0,h,12,size) || h[0]>>6!=2) goto malformed;
    offset=12u+4u*(h[0]&15u);
    if (h[0]&16u) {
        if (!extract(b,offset,x,4,size)) goto malformed;
        offset+=4u+4u*be16(x+2);
    }
    if (h[0]&32u) {
        if (!extract(b,size-1,x,1,size) || !x[0] || x[0]>size-offset) goto malformed;
        end-=x[0];
    }
    if (!extract(b,offset,n,1,end)) goto malformed;
    unsigned seq=be16(h+2);uint32_t stamp=be32(h+4),ssrc=be32(h+8);
    if ((flags&q->flag_discont) || (q->sequence>=0 && seq!=((unsigned)q->sequence+1u)%65536u)
        || (q->have_ssrc && ssrc!=q->ssrc)) loss(q,DISCONT);
    q->sequence=(int)seq;q->ssrc=ssrc;q->have_ssrc=1;
    if (q->partial && (q->partial->stamp!=stamp || q->partial->ssrc!=ssrc)) loss(q,MISSING_MARKER);
    if (!q->partial) {
        q->partial=calloc(1,sizeof(Unit));
        if (!q->partial) goto malformed;
        q->partial->started=now_ns();q->partial->stamp=stamp;q->partial->ssrc=ssrc;
    }
    Unit *u=q->partial;
    unsigned kind=n[0]&31u;
    if (n[0]&128u) goto malformed;
    if (kind>=1 && kind<=23) {
        if (u->fu) goto malformed;
        u->nals|=1u<<kind;
    } else if (kind==24) {
        if (u->fu || end-offset<4) goto malformed;
        size_t i=offset+1;
        while (i<end) {
            if (!extract(b,i,x,2,end)) goto malformed;
            unsigned length=be16(x);i+=2;
            if (!length || length>end-i || !extract(b,i,x,1,end)) goto malformed;
            unsigned nal=x[0]&31u;
            if (nal<1 || nal>23 || (x[0]&128u)) goto malformed;
            u->nals|=1u<<nal;i+=length;
        }
    } else if (kind==28) {
        if (!extract(b,offset,n,3,end)) goto malformed;
        unsigned nal=n[1]&31u,start=n[1]&128u,finish=n[1]&64u;
        if (nal<1 || nal>23 || (n[1]&32u)) goto malformed;
        if (start) { if (u->fu || finish) goto malformed;u->fu=nal; }
        else if (u->fu!=nal) goto malformed;
        if (finish) { u->nals|=1u<<nal;u->fu=0; }
    } else goto malformed;
    if (u->count>=MAX_PACKETS || u->size+size>MAX_BYTES || now_ns()-u->started>AGE_NS) {
        loss(q,PARTIAL_BOUND);gst_mini_object_unref(b);return;
    }
    u->buffers[u->count++]=b;u->size+=size;
    if (h[1]&128u) {
        if (u->fu) { loss(q,MALFORMED);return; }
        q->partial=NULL;admit(q,u);
    }
    return;
malformed:
    loss(q,MALFORMED);gst_mini_object_unref(b);
}
static void au(Queue *q,GstBuffer *b,size_t size,unsigned flags) {
    if (flags&q->flag_discont) loss(q,DISCONT);
    unsigned char *data=malloc(size);
    if (!data || gst_buffer_extract(b,0,data,size)!=size) {
        free(data);loss(q,MALFORMED);gst_mini_object_unref(b);return;
    }
    unsigned nals=0;int found=0;
    for (size_t i=0;i+3<size;i++) {
        size_t p=0;
        if (!data[i] && !data[i+1]) {
            if (data[i+2]==1) p=i+3;
            else if (i+4<size && !data[i+2] && data[i+3]==1) p=i+4;
        }
        if (p) {
            unsigned kind=data[p]&31u;
            if (!kind || kind>23 || data[p]&128u) { found=0;break; }
            nals|=1u<<kind;found=1;i=p;
        }
    }
    free(data);
    if (!found) { loss(q,MALFORMED);gst_mini_object_unref(b);return; }
    Unit *u=calloc(1,sizeof(Unit));
    if (!u) { loss(q,MALFORMED);gst_mini_object_unref(b);return; }
    u->buffers[0]=b;u->count=1;u->size=size;u->started=now_ns();u->nals=nals;admit(q,u);
}
static int chain(GstPad *pad,GstObject *parent,GstBuffer *buffer) {
    (void)parent;Queue *q=gst_pad_get_element_private(pad);
    pthread_mutex_lock(&q->mutex);
    int flow=q->flushing?-2:q->flow;
    if (flow) gst_mini_object_unref(buffer);
    else {
        size_t size=gst_buffer_get_size(buffer);unsigned flags=gst_buffer_get_flags(buffer);
        if (size>MAX_BYTES || (flags&q->flag_corrupted)) {
            loss(q,INVALID_BUFFER);gst_mini_object_unref(buffer);
        } else if (q->mode) rtp(q,buffer,size,flags);
        else au(q,buffer,size,flags);
        pthread_cond_broadcast(&q->condition);
    }
    pthread_mutex_unlock(&q->mutex);return flow;
}
static int chain_list(GstPad *pad,GstObject *parent,GstBufferList *list) {
    int flow=0;
    for (unsigned i=0;i<gst_buffer_list_length(list);i++) {
        flow=chain(pad,parent,gst_mini_object_ref(gst_buffer_list_get(list,i)));
        if (flow) break;
    }
    gst_mini_object_unref(list);return flow;
}
static void drain(void *data) {
    Queue *q=data;GstEvent *events[16];unsigned count;Unit *u;int eos;
    pthread_mutex_lock(&q->mutex);
    while (q->active && !q->flushing && !q->events_count && !q->pending && !q->eos)
        pthread_cond_wait(&q->condition,&q->mutex);
    if (!q->active || q->flushing) {
        pthread_mutex_unlock(&q->mutex);gst_pad_pause_task(q->src);return;
    }
    count=q->events_count;memcpy(events,q->events,count*sizeof(void *));q->events_count=0;
    u=q->pending;q->pending=NULL;eos=q->eos;
    if (u && now_ns()-u->started>AGE_NS) { loss(q,EXPIRED);unit_free(u);u=NULL; }
    pthread_mutex_unlock(&q->mutex);
    for (unsigned i=0;i<count;i++) gst_pad_push_event(q->src,events[i]);
    if (u) {
        int flow;
        if (q->mode) {
            GstBufferList *list=gst_buffer_list_new();
            for (unsigned i=0;i<u->count;i++) gst_buffer_list_insert(list,-1,u->buffers[i]);
            flow=gst_pad_push_list(q->src,list);
        } else flow=gst_pad_push(q->src,u->buffers[0]);
        free(u); /* buffer ownership transferred to Gst */
        pthread_mutex_lock(&q->mutex);q->flow=flow;q->counts[EMITTED]++;
        pthread_mutex_unlock(&q->mutex);
        if (flow) { gst_pad_pause_task(q->src);return; }
    }
    if (eos) { gst_pad_push_event(q->src,gst_event_new_eos());gst_pad_pause_task(q->src); }
}
static void *feedback(void *data) {
    Queue *q=data;
    for (;;) {
        pthread_mutex_lock(&q->mutex);
        if (!q->active) { pthread_mutex_unlock(&q->mutex);break; }
        uint64_t now=now_ns();
        if (q->pending && now-q->pending->started>AGE_NS) loss(q,EXPIRED);
        if (q->partial && now-q->partial->started>AGE_NS) loss(q,PARTIAL_BOUND);
        int request=q->request && now-q->last_request>=AGE_NS;
        uint64_t number=0;
        if (request) { q->last_request=now;number=++q->counts[REQUESTS]; }
        else {
            struct timespec until;
            now+=UINT64_C(10000000);until.tv_sec=(time_t)(now/UINT64_C(1000000000));
            until.tv_nsec=(long)(now%UINT64_C(1000000000));
            pthread_cond_timedwait(&q->condition,&q->mutex,&until);
        }
        pthread_mutex_unlock(&q->mutex);
        if (request) {
            char text[200];snprintf(text,sizeof(text),
                "GstForceKeyUnit, running-time=(guint64)18446744073709551615, all-headers=(boolean)true, count=(uint)%u",
                (unsigned)number);
            GstStructure *s=gst_structure_from_string(text,NULL);
            if (s) gst_pad_push_event(q->sink,gst_event_new_custom(q->custom_upstream,s));
        }
    }
    idcs_queue_unref(q);return NULL;
}
int idcs_queue_activate(void *data,int active) {
    Queue *q=data;
    pthread_mutex_lock(&q->mutex);
    q->active=active;
    if (active) { reset(q);q->flushing=0;q->flow=0;q->eos=0; }
    pthread_cond_broadcast(&q->condition);pthread_mutex_unlock(&q->mutex);
    if (active) {
        if (pthread_create(&q->feedback,NULL,feedback,queue_ref(q))) {
            idcs_queue_unref(q);return 0;
        }
        q->feedback_started=1;
        return gst_pad_start_task(q->src,drain,queue_ref(q),idcs_queue_unref);
    }
    int result=gst_pad_stop_task(q->src);
    if (q->feedback_started) { pthread_join(q->feedback,NULL);q->feedback_started=0; }
    return result;
}
/* Event kind is supplied by GI at rare stream/state boundaries: no private
 * GstEvent layout is read here. Borrowed event receives an owned native ref. */
int idcs_queue_event(void *data,void *event,int kind) {
    Queue *q=data;gst_mini_object_ref(event);
    pthread_mutex_lock(&q->mutex);
    if (kind==1) { /* FLUSH_START */
        q->flushing=1;reset(q);pthread_cond_broadcast(&q->condition);
        pthread_mutex_unlock(&q->mutex);return gst_pad_push_event(q->src,event);
    }
    if (kind==2) { /* FLUSH_STOP */
        q->flushing=0;q->eos=0;q->flow=0;
        pthread_mutex_unlock(&q->mutex);
        int result=gst_pad_push_event(q->src,event);
        pthread_mutex_lock(&q->mutex);q->flow=0;q->flushing=0;q->eos=0;
        int active=q->active;pthread_mutex_unlock(&q->mutex);
        if (active) gst_pad_start_task(q->src,drain,queue_ref(q),idcs_queue_unref);
        return result;
    }
    if (kind==3) { q->eos=1;gst_mini_object_unref(event); }
    else {
        if (q->pending || q->partial) loss(q,STREAM_BOUNDARY);
        if (q->events_count>=16) {
            pthread_mutex_unlock(&q->mutex);gst_mini_object_unref(event);return 0;
        }
        q->events[q->events_count++]=event;
    }
    pthread_cond_broadcast(&q->condition);pthread_mutex_unlock(&q->mutex);return 1;
}
void idcs_queue_loss(void *data) {
    Queue *q=data;pthread_mutex_lock(&q->mutex);loss(q,OVERRUN);
    pthread_cond_broadcast(&q->condition);pthread_mutex_unlock(&q->mutex);
}
unsigned idcs_queue_snapshot(void *data,uint64_t *out,unsigned capacity) {
    Queue *q=data;if (capacity<COUNTERS+7) return 0;
    pthread_mutex_lock(&q->mutex);memcpy(out,q->counts,sizeof(q->counts));
    out[COUNTERS]=q->pending?q->pending->count:0;
    out[COUNTERS+1]=q->partial?q->partial->count:0;
    out[COUNTERS+2]=q->pending?q->pending->size:0;
    out[COUNTERS+3]=q->partial?q->partial->size:0;
    out[COUNTERS+4]=(uint64_t)q->waiting;
    out[COUNTERS+5]=q->sequence<0?UINT64_MAX:(uint64_t)q->sequence;
    out[COUNTERS+6]=(uint64_t)q->active;
    pthread_mutex_unlock(&q->mutex);return COUNTERS+7;
}

int idcs_queue_set_mode(void *data,int mode) {
    Queue *q=data;pthread_mutex_lock(&q->mutex);
    int ok=!q->active;if (ok) q->mode=mode;
    pthread_mutex_unlock(&q->mutex);return ok;
}

int idcs_event_type(void *event,unsigned offset) {
    int type;memcpy(&type,(unsigned char *)event+offset,sizeof(type));return type;
}
static int event_sink(GstPad *pad,GstObject *parent,GstEvent *event) {
    (void)parent;Queue *q=gst_pad_get_element_private(pad);
    int type=idcs_event_type(event,q->event_type_offset),kind=0;
    if (type==q->caps_type) {
        GstCaps *caps=NULL;gst_event_parse_caps(event,&caps);
        const GstStructure *s=caps?gst_caps_get_structure(caps,0):NULL;
        const char *name=s?gst_structure_get_name(s):NULL;
        int valid=name && !strcmp(name,q->mode?"application/x-rtp":"video/x-h264");
        if (valid && !q->mode) {
            const char *alignment=gst_structure_get_string(s,"alignment");
            const char *format=gst_structure_get_string(s,"stream-format");
            valid=alignment && format && !strcmp(alignment,"au") && !strcmp(format,"byte-stream");
        }
        if (!valid) { gst_mini_object_unref(event);return 0; }
    }
    if (type==q->flush_start_type) kind=1;
    else if (type==q->flush_stop_type) kind=2;
    else if (type==q->eos_type) kind=3;
    int result=idcs_queue_event(q,event,kind);
    gst_mini_object_unref(event);return result;
}
static int event_src(GstPad *pad,GstObject *parent,GstEvent *event) {
    (void)parent;Queue *q=gst_pad_get_element_private(pad);
    return gst_pad_push_event(q->sink,event);
}
void *idcs_queue_attach(void *sink,void *src,int mode,unsigned discont,unsigned corrupted,int custom,unsigned event_offset,int flush_start,int flush_stop,int eos,int caps) {
    Queue *q=calloc(1,sizeof(Queue));if (!q) return NULL;
    atomic_init(&q->refs,1);pthread_mutex_init(&q->mutex,NULL);
    pthread_condattr_t attr;pthread_condattr_init(&attr);pthread_condattr_setclock(&attr,CLOCK_MONOTONIC);
    pthread_cond_init(&q->condition,&attr);pthread_condattr_destroy(&attr);
    q->event_type_offset=event_offset;q->flush_start_type=flush_start;
    q->flush_stop_type=flush_stop;q->eos_type=eos;q->caps_type=caps;
    q->sink=sink;q->src=src;q->mode=mode;q->flag_discont=discont;
    q->flag_corrupted=corrupted;q->custom_upstream=custom;q->sequence=-1;q->waiting=1;
    gst_pad_set_element_private(sink,q);gst_pad_set_element_private(src,q);
    gst_pad_set_chain_function_full(sink,chain,queue_ref(q),idcs_queue_unref);
    gst_pad_set_chain_list_function_full(sink,chain_list,queue_ref(q),idcs_queue_unref);
    gst_pad_set_event_function_full(sink,event_sink,queue_ref(q),idcs_queue_unref);
    gst_pad_set_event_function_full(src,event_src,queue_ref(q),idcs_queue_unref);
    return q;
}

unsigned idcs_queue_abi_version(void) { return 2; }
