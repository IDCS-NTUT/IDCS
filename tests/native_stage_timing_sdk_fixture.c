#include <gst/gst.h>
#include "gstnvdsmeta.h"
#include "nvds_latency_meta.h"
#include <stdio.h>
#include <math.h>
extern void *idcs_timing_new(void);
extern void idcs_timing_unref(void *);
extern void idcs_timing_consume(void *,GstBuffer *,guint64,double *);
int main(int argc,char **argv){
 gst_init(&argc,&argv);
 GstBuffer *b=gst_buffer_new();NvDsBatchMeta *batch=nvds_create_batch_meta(1);
 NvDsMeta *meta=gst_buffer_add_nvds_meta(b,batch,NULL,nvds_batch_meta_copy_func,nvds_batch_meta_release_func);
 if(!meta){return 2;}
 meta->meta_type=NVDS_BATCH_GST_META;
 NvDsFrameMeta *f=nvds_acquire_frame_meta_from_pool(batch);f->source_id=3;f->pad_index=3;f->frame_num=17;nvds_add_frame_meta_to_batch(batch,f);
 if(!nvds_set_input_system_timestamp(b,"primary"))return 3;
 g_usleep(10000);if(!nvds_set_output_system_timestamp(b,"primary"))return 4;
 int found=0;
 for(NvDsMetaList *it=batch->batch_user_meta_list;it;it=it->next){
  NvDsUserMeta *u=it->data;if(u->base_meta.meta_type!=NVDS_LATENCY_MEASUREMENT_META)continue;
  NvDsMetaCompLatency *c=u->user_meta_data;
  printf("component=%s source_id=%u frame_num=%u pad_index=%u in=%.6f out=%.6f elapsed=%.6f\n",c->component_name,c->source_id,c->frame_num,c->pad_index,c->in_system_timestamp,c->out_system_timestamp,c->out_system_timestamp-c->in_system_timestamp);found++;
 }
 printf("enable=%d silent=%d found=%d sizeof_comp=%zu sizeof_frame=%zu\n",nvds_get_enable_latency_measurement(),nvds_get_latency_measurement_silent(),found,sizeof(NvDsMetaCompLatency),sizeof(NvDsFrameLatencyInfo));
 void *timing=idcs_timing_new();double out[3];idcs_timing_consume(timing,b,123,out);
 printf("adapter_rx_unavailable=%d adapter_primary=%.6f adapter_tracker_unavailable=%d\n",isnan(out[0]),out[1],isnan(out[2]));
 int valid=found==1&&isnan(out[0])&&out[1]>=9&&out[1]<1000&&isnan(out[2]);
 idcs_timing_unref(timing);gst_buffer_unref(b);return valid?0:5;
}
