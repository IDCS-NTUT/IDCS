/* Native health readout and semantic input-time adapter.
 * Generic elapsed measurement is NVIDIA's component metadata; Gst latency/stats
 * remain the bounded diagnostic tracer. The adapter exists because those APIs
 * do not expose our on-demand, bounded local cadence/PTS/rx-monotonic contract.
 * No FIFO decode pairing, media mutation, GPU operation, IO or Python callback.
 */
#include <gst/gst.h>
#include "gstnvdsmeta.h"
#include "nvds_latency_meta.h"
#include <math.h>
#include <stdint.h>
#define CAP 256
#define STAGES 5
typedef struct {guint64 ns,pts;} Sample;
typedef struct {Sample samples[CAP];guint64 count,invalid,nonmono,regress;guint next,size;} Ring;
typedef struct {guint64 pts,ns;gboolean valid;} Input;
typedef struct {GMutex mutex;gint refs;Ring ring[STAGES];Input inputs[CAP];guint next;guint64 metadata,matched,missing;gint dropped[STAGES+1];gint dropped_metadata;} Timing;
typedef struct {Timing *timing;guint stage;} Hook;
static void release(gpointer value){Timing *t=value;if(g_atomic_int_dec_and_test(&t->refs)){g_mutex_clear(&t->mutex);g_free(t);}}
static void hook_free(gpointer value){Hook *h=value;release(h->timing);g_free(h);}
static void input(Timing *t,guint64 pts,guint64 ns){
 for(guint i=0;i<CAP;i++){if(t->inputs[i].valid&&t->inputs[i].pts==pts){t->inputs[i].ns=ns;return;}}
 t->inputs[t->next]=(Input){pts,ns,TRUE};t->next=(t->next+1)%CAP;
}
static GstPadProbeReturn observe(GstPad *pad,GstPadProbeInfo *info,gpointer value){
 (void)pad;Hook *h=value;Timing *t=h->timing;GstBuffer *b=GST_PAD_PROBE_INFO_BUFFER(info);if(!b){return GST_PAD_PROBE_OK;}
 guint64 ns=(guint64)g_get_monotonic_time()*1000,pts=GST_BUFFER_PTS(b);
 if(!g_mutex_trylock(&t->mutex)){g_atomic_int_inc(&t->dropped[h->stage]);return GST_PAD_PROBE_OK;}
 if(h->stage<STAGES){Ring *r=&t->ring[h->stage];r->count++;
  if(!GST_CLOCK_TIME_IS_VALID(pts)||pts>=G_MAXINT64){r->invalid++;}
  else {Sample prev=r->samples[(r->next+CAP-1)%CAP];
   if(r->size&&ns<=prev.ns){r->regress++;}
   else {if(r->size&&pts<=prev.pts){r->nonmono++;}r->samples[r->next]=(Sample){ns,pts};r->next=(r->next+1)%CAP;r->size=MIN(r->size+1,CAP);}
  }
 }
 if((h->stage==1||h->stage==STAGES)&&GST_CLOCK_TIME_IS_VALID(pts)&&pts<G_MAXINT64){input(t,pts,ns);}
 g_mutex_unlock(&t->mutex);return GST_PAD_PROBE_OK;
}
/* Prime SDK process-wide settings through its public GstMeta initializer,
 * before any codec element is constructed. Codec g_getenv diagnostics can then
 * be cleared while SDK component measurement/silence stay initialized. */
int idcs_timing_initialize_sdk(void){
 GstBuffer *buffer=gst_buffer_new();if(!buffer){return 0;}
 GstNvDsMeta *meta=gst_buffer_add_nvds_meta(buffer,NULL,NULL,NULL,NULL);
 int enabled=meta&&nvds_get_enable_latency_measurement()&&nvds_get_latency_measurement_silent();
 gst_buffer_unref(buffer);return enabled;
}
void *idcs_timing_new(void){Timing *t=g_new0(Timing,1);g_mutex_init(&t->mutex);t->refs=1;return t;}
void idcs_timing_unref(void *p){release(p);}
gulong idcs_timing_attach(void *p,GstPad *pad,guint stage){
 if(!p||!pad||stage>STAGES){return 0;}Timing *t=p;Hook *h=g_new0(Hook,1);h->timing=t;h->stage=stage;g_atomic_int_inc(&t->refs);
 return gst_pad_add_probe(pad,GST_PAD_PROBE_TYPE_BUFFER,observe,h,hook_free);
}
/* [count,invalid,nonmono,regress,size,dropped] followed by oldest-first ns/pts pairs. */
guint idcs_timing_snapshot(void *p,guint stage,guint64 *out){
 Timing *t=p;if(stage>=STAGES){return 0;}g_mutex_lock(&t->mutex);Ring *r=&t->ring[stage];
 out[0]=r->count;out[1]=r->invalid;out[2]=r->nonmono;out[3]=r->regress;out[4]=r->size;out[5]=g_atomic_int_get(&t->dropped[stage]);
 for(guint i=0;i<r->size;i++){Sample s=r->samples[(r->next+CAP-r->size+i)%CAP];out[6+2*i]=s.ns;out[7+2*i]=s.pts;}
 guint n=r->size;g_mutex_unlock(&t->mutex);return n;
}
/* outputs: rx monotonic ms, primary elapsed ms, tracker elapsed ms.
 * Unavailable elapsed values are NaN. This reads current-buffer SDK metadata;
 * component IDs are diagnostic only, never source identity or capture age. */
void idcs_timing_consume(void *p,GstBuffer *buffer,guint64 pts,double *out){
 Timing *t=p;out[0]=out[1]=out[2]=NAN;
 if(g_mutex_trylock(&t->mutex)){t->metadata++;
 for(guint i=0;i<CAP;i++){if(t->inputs[i].valid&&t->inputs[i].pts==pts){out[0]=t->inputs[i].ns/1e6;t->inputs[i].valid=FALSE;t->matched++;break;}}
 if(!isfinite(out[0])){t->missing++;}g_mutex_unlock(&t->mutex);
 }else{g_atomic_int_inc(&t->dropped_metadata);}
 NvDsBatchMeta *batch=gst_buffer_get_nvds_batch_meta(buffer);if(!batch){return;}
 for(NvDsMetaList *it=batch->batch_user_meta_list;it;it=it->next){
  NvDsUserMeta *u=it->data;if(!u||u->base_meta.meta_type!=NVDS_LATENCY_MEASUREMENT_META||!u->user_meta_data){continue;}
  NvDsMetaCompLatency *c=u->user_meta_data;double elapsed=c->out_system_timestamp-c->in_system_timestamp;
  if(!isfinite(elapsed)||elapsed<0||c->in_system_timestamp<=0||c->out_system_timestamp<=0){continue;}
  if(g_strcmp0(c->component_name,"primary")==0){out[1]=elapsed;}
  if(g_strcmp0(c->component_name,"tracker")==0){out[2]=elapsed;}
 }
}
void idcs_timing_counts(void *p,guint64 *out){Timing *t=p;g_mutex_lock(&t->mutex);out[0]=t->metadata;out[1]=t->matched;out[2]=t->missing;out[3]=g_atomic_int_get(&t->dropped_metadata);out[4]=g_atomic_int_get(&t->dropped[STAGES]);g_mutex_unlock(&t->mutex);}
