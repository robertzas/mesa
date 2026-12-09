/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/**
 * This file implements VkQueue, VkFence, and VkSemaphore
 */

#include "pvr_queue.h"

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "pvr_cmd_buffer.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_job_compute.h"
#include "pvr_job_context.h"
#include "pvr_job_render.h"
#include "pvr_job_transfer.h"
#include "pvr_limits.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline.h"
#include "pvr_rt_dataset.h"

#include "util/macros.h"
#include "util/u_atomic.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/u_debug.h"
#include "vk_alloc.h"
#include "vk_fence.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_queue.h"
#include "vk_semaphore.h"
#include "vk_sync.h"
#include "vk_sync_dummy.h"
#include "vk_util.h"

static inline enum pvr_winsys_ctx_priority
pvr_winsys_from_vk_queue_priority(const VkQueueGlobalPriority priority)
{
   switch (priority) {
   case VK_QUEUE_GLOBAL_PRIORITY_LOW:
      return PVR_WINSYS_CTX_PRIORITY_LOW;
   case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM:
      return PVR_WINSYS_CTX_PRIORITY_MEDIUM;
   default:
      UNREACHABLE("Invalid queue global priority.");
   }
}

static VkResult pvr_driver_queue_submit(struct vk_queue *queue,
                                        struct vk_queue_submit *submit);

static VkResult pvr_queue_init(struct pvr_device *device,
                               struct pvr_queue *queue,
                               const VkDeviceQueueCreateInfo *pCreateInfo,
                               uint32_t index_in_family)
{
   struct pvr_transfer_ctx *transfer_ctx;
   struct pvr_compute_ctx *compute_ctx;
   struct pvr_compute_ctx *query_ctx;
   struct pvr_render_ctx *gfx_ctx;
   VkResult result;

   const VkDeviceQueueGlobalPriorityCreateInfo *gp =
      vk_find_struct_const(pCreateInfo->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);

   const VkQueueGlobalPriority global_priority =
      gp ? gp->globalPriority : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;

   if (global_priority == VK_QUEUE_GLOBAL_PRIORITY_REALTIME ||
       global_priority == VK_QUEUE_GLOBAL_PRIORITY_HIGH) {
      return VK_ERROR_NOT_PERMITTED;
   }

   *queue = (struct pvr_queue){ 0 };

   result =
      vk_queue_init(&queue->vk, &device->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS)
      return result;

   if (device->ws->features.supports_threaded_submit) {
      result = vk_queue_enable_submit_thread(&queue->vk);
      if (result != VK_SUCCESS)
         goto err_vk_queue_finish;
   }

   result = pvr_arch_transfer_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &transfer_ctx);
   if (result != VK_SUCCESS)
      goto err_vk_queue_finish;

   result = pvr_arch_compute_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &compute_ctx);
   if (result != VK_SUCCESS)
      goto err_transfer_ctx_destroy;

   result = pvr_arch_compute_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &query_ctx);
   if (result != VK_SUCCESS)
      goto err_compute_ctx_destroy;

   result = pvr_arch_render_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &gfx_ctx);
   if (result != VK_SUCCESS)
      goto err_query_ctx_destroy;

   queue->device = device;
   queue->gfx_ctx = gfx_ctx;
   queue->compute_ctx = compute_ctx;
   queue->query_ctx = query_ctx;
   queue->transfer_ctx = transfer_ctx;

   queue->vk.driver_submit = pvr_driver_queue_submit;

   return VK_SUCCESS;

err_query_ctx_destroy:
   pvr_arch_compute_ctx_destroy(query_ctx);

err_compute_ctx_destroy:
   pvr_arch_compute_ctx_destroy(compute_ctx);

err_transfer_ctx_destroy:
   pvr_arch_transfer_ctx_destroy(transfer_ctx);

err_vk_queue_finish:
   vk_queue_finish(&queue->vk);

   return result;
}

VkResult pvr_arch_queues_create(struct pvr_device *device,
                                const VkDeviceCreateInfo *pCreateInfo)
{
   VkResult result;

   if (device->pdevice->dev_info.ident.arch != PVR_DEVICE_ARCH_ROGUE) {
      pvr_finishme(
         "Missing support for creating queues for %s architecture",
         pvr_device_arch_to_str(device->pdevice->dev_info.ident.arch));
      return VK_SUCCESS;
   }

   /* Check requested queue families and queues */
   assert(pCreateInfo->queueCreateInfoCount == 1);
   assert(pCreateInfo->pQueueCreateInfos[0].queueFamilyIndex == 0);
   assert(pCreateInfo->pQueueCreateInfos[0].queueCount <= PVR_MAX_QUEUES);

   const VkDeviceQueueCreateInfo *queue_create =
      &pCreateInfo->pQueueCreateInfos[0];

   device->queues = vk_alloc(&device->vk.alloc,
                             queue_create->queueCount * sizeof(*device->queues),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device->queues)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   device->queue_count = 0;

   for (uint32_t i = 0; i < queue_create->queueCount; i++) {
      result = pvr_queue_init(device, &device->queues[i], queue_create, i);
      if (result != VK_SUCCESS)
         goto err_queues_finish;

      device->queue_count++;
   }

   return VK_SUCCESS;

err_queues_finish:
   pvr_arch_queues_destroy(device);
   return result;
}

static void pvr_queue_finish(struct pvr_queue *queue)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(queue->next_job_wait_sync); i++) {
      if (queue->next_job_wait_sync[i])
         vk_sync_destroy(&queue->device->vk, queue->next_job_wait_sync[i]);
   }

   for (uint32_t i = 0; i < ARRAY_SIZE(queue->last_job_signal_sync); i++) {
      if (queue->last_job_signal_sync[i])
         vk_sync_destroy(&queue->device->vk, queue->last_job_signal_sync[i]);
   }

   if (queue->chain_sync)
      vk_sync_destroy(&queue->device->vk, queue->chain_sync);

   pvr_arch_render_ctx_destroy(queue->gfx_ctx);
   pvr_arch_compute_ctx_destroy(queue->query_ctx);
   pvr_arch_compute_ctx_destroy(queue->compute_ctx);
   pvr_arch_transfer_ctx_destroy(queue->transfer_ctx);

   vk_queue_finish(&queue->vk);
}

void pvr_arch_queues_destroy(struct pvr_device *device)
{
   if (device->pdevice->dev_info.ident.arch != PVR_DEVICE_ARCH_ROGUE) {
      pvr_finishme(
         "Missing support for destroying queues for %s architecture",
         pvr_device_arch_to_str(device->pdevice->dev_info.ident.arch));
      return;
   }

   for (uint32_t q_idx = 0; q_idx < device->queue_count; q_idx++)
      pvr_queue_finish(&device->queues[q_idx]);

   vk_free(&device->vk.alloc, device->queues);
}

static void pvr_update_job_syncs(struct pvr_device *device,
                                 struct pvr_queue *queue,
                                 struct vk_sync *new_signal_sync,
                                 enum pvr_job_type submitted_job_type)
{
   if (queue->next_job_wait_sync[submitted_job_type]) {
      vk_sync_destroy(&device->vk,
                      queue->next_job_wait_sync[submitted_job_type]);
      queue->next_job_wait_sync[submitted_job_type] = NULL;
   }

   queue->chain_copy_mask &= ~BITFIELD_BIT(submitted_job_type);

   if (queue->last_job_signal_sync[submitted_job_type]) {
      vk_sync_destroy(&device->vk,
                      queue->last_job_signal_sync[submitted_job_type]);
   }

   queue->last_job_signal_sync[submitted_job_type] = new_signal_sync;
}

DEBUG_GET_ONCE_BOOL_OPTION(jt_rt_wait, "PVR_JT_RT_WAIT", false)
DEBUG_GET_ONCE_BOOL_OPTION(jt_rt_log, "PVR_JT_RT_LOG", false)
DEBUG_GET_ONCE_BOOL_OPTION(jt_rt_skip_done, "PVR_JT_RT_SKIP_DONE", false)
DEBUG_GET_ONCE_BOOL_OPTION(jt_rt_any, "PVR_JT_RT_ANY", false)
DEBUG_GET_ONCE_NUM_OPTION(jt_geom_lf, "PVR_JT_GEOM_LF", 2)

static VkResult pvr_queue_add_geom_wait(struct pvr_device *device,
                                        struct pvr_queue *queue,
                                        struct vk_sync *sync)
{
   struct vk_sync_wait waits[2];
   uint32_t wait_count = 0;
   struct vk_sync *new_sync;
   VkResult result;

   if (queue->next_job_wait_sync[PVR_JOB_TYPE_GEOM]) {
      waits[wait_count++] = (struct vk_sync_wait){
         .sync = queue->next_job_wait_sync[PVR_JOB_TYPE_GEOM],
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = 0,
      };
   }

   waits[wait_count++] = (struct vk_sync_wait){
      .sync = sync,
      .stage_mask = ~(VkPipelineStageFlags2)0,
      .wait_value = 0,
   };

   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &new_sync);
   if (result != VK_SUCCESS)
      return result;

   result = device->ws->ops->null_job_submit(device->ws,
                                             waits,
                                             wait_count,
                                             &(struct vk_sync_signal){
                                                .sync = new_sync,
                                                .stage_mask =
                                                   ~(VkPipelineStageFlags2)0,
                                                .signal_value = 0,
                                             });
   if (result != VK_SUCCESS) {
      vk_sync_destroy(&device->vk, new_sync);
      return result;
   }

   if (queue->next_job_wait_sync[PVR_JOB_TYPE_GEOM])
      vk_sync_destroy(&device->vk, queue->next_job_wait_sync[PVR_JOB_TYPE_GEOM]);

   queue->next_job_wait_sync[PVR_JOB_TYPE_GEOM] = new_sync;
   queue->chain_copy_mask &= ~BITFIELD_BIT(PVR_JOB_TYPE_GEOM);

   return VK_SUCCESS;
}

static VkResult pvr_rt_note_frag(struct pvr_device *device,
                                 struct pvr_rt_dataset *rt_dataset,
                                 uint32_t rt_data_idx,
                                 struct vk_sync *frag_sync)
{
   VkResult result;

   if (!rt_dataset->frag_done[rt_data_idx]) {
      result = vk_sync_create(&device->vk,
                              &device->pdevice->ws->syncobj_type,
                              0U,
                              0UL,
                              &rt_dataset->frag_done[rt_data_idx]);
      if (result != VK_SUCCESS)
         return result;
   }

   return device->ws->ops->null_job_submit(
      device->ws,
      &(struct vk_sync_wait){
         .sync = frag_sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = 0,
      },
      1,
      &(struct vk_sync_signal){
         .sync = rt_dataset->frag_done[rt_data_idx],
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .signal_value = 0,
      });
}

static VkResult
pvr_process_graphics_cmd_for_view(struct pvr_device *device,
                                  struct pvr_queue *queue,
                                  struct pvr_cmd_buffer *cmd_buffer,
                                  struct pvr_sub_cmd_gfx *sub_cmd,
                                  uint32_t view_index)
{
   pvr_dev_addr_t original_ctrl_stream_addr = { 0 };
   struct pvr_render_job *job = &sub_cmd->job;
   struct vk_sync *geom_signal_sync;
   struct vk_sync *frag_signal_sync = NULL;
   VkResult result;

   job->ds.addr = PVR_DEV_ADDR_OFFSET(job->ds.addr, job->ds.layer_size *
      (view_index + job->ds.base_array_layer));
   job->view_state.view_index = view_index;

   struct pvr_rt_dataset *rt_dataset = job->view_state.rt_datasets[view_index];
   const bool rt_wait = rt_dataset && debug_get_option_jt_rt_wait();
   const uint32_t rt_data_idx = rt_dataset ? rt_dataset->rt_data_idx : 0;

   if (rt_dataset && debug_get_option_jt_rt_log()) {
      VkResult pend = VK_NOT_READY;
      if (rt_dataset->frag_done[rt_data_idx])
         pend = vk_sync_wait(&device->vk,
                             rt_dataset->frag_done[rt_data_idx],
                             0,
                             VK_SYNC_WAIT_COMPLETE,
                             0);
      VkResult lf = VK_NOT_READY, lg = VK_NOT_READY;
      if (queue->last_job_signal_sync[PVR_JOB_TYPE_FRAG])
         lf = vk_sync_wait(&device->vk,
                           queue->last_job_signal_sync[PVR_JOB_TYPE_FRAG],
                           0,
                           VK_SYNC_WAIT_COMPLETE,
                           0);
      if (queue->last_job_signal_sync[PVR_JOB_TYPE_GEOM])
         lg = vk_sync_wait(&device->vk,
                           queue->last_job_signal_sync[PVR_JOB_TYPE_GEOM],
                           0,
                           VK_SYNC_WAIT_COMPLETE,
                           0);
      mesa_logi("rtlog G %" PRIu64 " %p %ux%u %u %d %d %d %d %d %d",
                os_time_get_nano() / 1000,
                (void *)rt_dataset,
                rt_dataset->width,
                rt_dataset->height,
                rt_data_idx,
                job->run_frag,
                pend,
                lf,
                lg,
                queue->next_job_wait_sync[PVR_JOB_TYPE_GEOM] != NULL,
                job->jt_native);
   }

   for (uint32_t i = 0; rt_wait && i < ROGUE_NUM_RTDATAS; i++) {
      if (i != rt_data_idx && !debug_get_option_jt_rt_any())
         continue;

      if (!rt_dataset->frag_done[i])
         continue;

      if (debug_get_option_jt_rt_skip_done() &&
          vk_sync_wait(&device->vk,
                       rt_dataset->frag_done[i],
                       0,
                       VK_SYNC_WAIT_COMPLETE,
                       0) == VK_SUCCESS) {
         continue;
      }

      if (debug_get_option_jt_rt_log())
         mesa_logi("rtlog W %p %u %u", (void *)rt_dataset, rt_data_idx, i);

      result = pvr_queue_add_geom_wait(device, queue, rt_dataset->frag_done[i]);
      if (result != VK_SUCCESS)
         return result;
   }

   if ((debug_get_option_jt_geom_lf() & (job->jt_native ? 2 : 1)) &&
       queue->last_job_signal_sync[PVR_JOB_TYPE_FRAG]) {
      result = pvr_queue_add_geom_wait(device,
                                       queue,
                                       queue->last_job_signal_sync[PVR_JOB_TYPE_FRAG]);
      if (result != VK_SUCCESS)
         return result;
   }

   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &geom_signal_sync);
   if (result != VK_SUCCESS)
      return result;

   if (job->run_frag) {
      result = vk_sync_create(&device->vk,
                              &device->pdevice->ws->syncobj_type,
                              0U,
                              0UL,
                              &frag_signal_sync);
      if (result != VK_SUCCESS)
         goto err_destroy_geom_sync;
   }

   /* FIXME: DoShadowLoadOrStore() */

   /* Perform two render submits when using multiple framebuffer layers. The
    * first submit contains just geometry, while the second only terminates
    * (and triggers the fragment render if originally specified). This is needed
    * because the render target cache gets cleared on terminating submits, which
    * could result in missing primitives.
    */
   if (pvr_sub_cmd_gfx_requires_split_submit(sub_cmd)) {
      /* If fragment work shouldn't be run there's no need for a split,
       * and if geometry_terminate is false this kick can't have a fragment
       * stage without another terminating geometry kick.
       */
      assert(job->geometry_terminate && job->run_frag);

      /* First submit must not touch fragment work. */
      job->geometry_terminate = false;
      job->run_frag = false;

      result = pvr_arch_render_job_submit(
         queue->gfx_ctx,
         &sub_cmd->job,
         queue->next_job_wait_sync[PVR_JOB_TYPE_GEOM],
         NULL,
         NULL,
         NULL);

      job->geometry_terminate = true;
      job->run_frag = true;

      if (result != VK_SUCCESS)
         goto err_destroy_frag_sync;

      original_ctrl_stream_addr = job->ctrl_stream_addr;

      /* Second submit contains only a trivial control stream to terminate the
       * geometry work.
       */
      assert(sub_cmd->terminate_ctrl_stream);
      job->ctrl_stream_addr = sub_cmd->terminate_ctrl_stream->vma->dev_addr;
   } else if (sub_cmd->view_index_wanted) {
      original_ctrl_stream_addr = job->ctrl_stream_addr;
      job->ctrl_stream_addr.addr =
         sub_cmd->multiview_ctrl_stream->vma->dev_addr.addr +
         (view_index * PVR_DW_TO_BYTES(sub_cmd->multiview_ctrl_stream_stride));
   }

   result =
      pvr_arch_render_job_submit(queue->gfx_ctx,
                                 &sub_cmd->job,
                                 queue->next_job_wait_sync[PVR_JOB_TYPE_GEOM],
                                 queue->next_job_wait_sync[PVR_JOB_TYPE_FRAG],
                                 geom_signal_sync,
                                 frag_signal_sync);

   if (original_ctrl_stream_addr.addr > 0)
      job->ctrl_stream_addr = original_ctrl_stream_addr;

   if (result != VK_SUCCESS)
      goto err_destroy_frag_sync;

   if (rt_wait && job->run_frag) {
      result = pvr_rt_note_frag(device, rt_dataset, rt_data_idx, frag_signal_sync);
      if (result != VK_SUCCESS)
         goto err_destroy_frag_sync;
   }

   pvr_update_job_syncs(device, queue, geom_signal_sync, PVR_JOB_TYPE_GEOM);

   if (job->run_frag)
      pvr_update_job_syncs(device, queue, frag_signal_sync, PVR_JOB_TYPE_FRAG);

   /* FIXME: DoShadowLoadOrStore() */

   return VK_SUCCESS;

err_destroy_frag_sync:
   if (frag_signal_sync)
      vk_sync_destroy(&device->vk, frag_signal_sync);
err_destroy_geom_sync:
   vk_sync_destroy(&device->vk, geom_signal_sync);

   return result;
}

static VkResult pvr_process_graphics_cmd(struct pvr_device *device,
                                         struct pvr_queue *queue,
                                         struct pvr_cmd_buffer *cmd_buffer,
                                         struct pvr_sub_cmd_gfx *sub_cmd)
{
   const pvr_dev_addr_t ds_addr = sub_cmd->job.ds.addr;

   u_foreach_bit (view_idx, sub_cmd->view_mask) {
      VkResult result;

      result = pvr_process_graphics_cmd_for_view(device,
                                                 queue,
                                                 cmd_buffer,
                                                 sub_cmd,
                                                 view_idx);
      sub_cmd->job.ds.addr = ds_addr;

      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

static VkResult pvr_process_compute_cmd(struct pvr_device *device,
                                        struct pvr_queue *queue,
                                        struct pvr_sub_cmd_compute *sub_cmd)
{
   struct vk_sync *sync;
   VkResult result;

   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &sync);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_arch_compute_job_submit(
      queue->compute_ctx,
      sub_cmd,
      queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE],
      sync);
   if (result != VK_SUCCESS) {
      vk_sync_destroy(&device->vk, sync);
      return result;
   }

   pvr_update_job_syncs(device, queue, sync, PVR_JOB_TYPE_COMPUTE);

   return result;
}

static VkResult pvr_process_transfer_cmds(struct pvr_device *device,
                                          struct pvr_queue *queue,
                                          struct pvr_sub_cmd_transfer *sub_cmd)
{
   struct vk_sync *sync;
   VkResult result;

   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &sync);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_arch_transfer_job_submit(
      queue->transfer_ctx,
      sub_cmd,
      queue->next_job_wait_sync[PVR_JOB_TYPE_TRANSFER],
      sync);
   if (result != VK_SUCCESS) {
      vk_sync_destroy(&device->vk, sync);
      return result;
   }

   pvr_update_job_syncs(device, queue, sync, PVR_JOB_TYPE_TRANSFER);

   return result;
}

static VkResult pvr_process_query_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_sub_cmd_compute *sub_cmd)
{
   struct vk_sync *sync;
   VkResult result;

   /* TODO: Currently we add barrier event sub commands to handle the sync
    * necessary for the different query types. Would we get any speed
    * up in processing the queue by doing that sync here without using event sub
    * commands?
    */

   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &sync);
   if (result != VK_SUCCESS)
      return result;

   result =
      pvr_arch_compute_job_submit(queue->query_ctx,
                                  sub_cmd,
                                  queue->next_job_wait_sync[PVR_JOB_TYPE_QUERY],
                                  sync);
   if (result != VK_SUCCESS) {
      vk_sync_destroy(&device->vk, sync);
      return result;
   }

   pvr_update_job_syncs(device, queue, sync, PVR_JOB_TYPE_QUERY);

   return result;
}

DEBUG_GET_ONCE_NUM_OPTION(jt_barrier_cpu_wait, "PVR_JT_BARRIER_CPU_WAIT", 0)

static VkResult
pvr_process_event_cmd_barrier(struct pvr_device *device,
                              struct pvr_queue *queue,
                              struct pvr_sub_cmd_event_barrier *sub_cmd)
{
   const uint32_t src_mask = sub_cmd->wait_for_stage_mask;
   const uint32_t dst_mask = sub_cmd->wait_at_stage_mask;
   struct vk_sync_wait wait_syncs[PVR_JOB_TYPE_MAX + 1];
   uint32_t src_wait_count = 0;
   VkResult result;

   assert(!(src_mask &
            ~(PVR_PIPELINE_STAGE_ALL_BITS | PVR_PIPELINE_STAGE_QUERY_BIT)));
   assert(!(dst_mask &
            ~(PVR_PIPELINE_STAGE_ALL_BITS | PVR_PIPELINE_STAGE_QUERY_BIT)));

   u_foreach_bit (stage, src_mask) {
      if (queue->last_job_signal_sync[stage]) {
         wait_syncs[src_wait_count++] = (struct vk_sync_wait){
            .sync = queue->last_job_signal_sync[stage],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }
   }

   /* No previous src jobs that need finishing so no need for a barrier. */
   if (src_wait_count == 0)
      return VK_SUCCESS;

   if (debug_get_option_jt_barrier_cpu_wait() &&
       (src_mask & debug_get_option_jt_barrier_cpu_wait())) {
      result = vk_sync_wait_many(&device->vk,
                                 src_wait_count,
                                 wait_syncs,
                                 VK_SYNC_WAIT_COMPLETE,
                                 UINT64_MAX);
      if (result != VK_SUCCESS)
         return result;
   }

   u_foreach_bit (stage, dst_mask) {
      uint32_t wait_count = src_wait_count;
      struct vk_sync_signal signal;
      struct vk_sync *signal_sync;

      result = vk_sync_create(&device->vk,
                              &device->pdevice->ws->syncobj_type,
                              0U,
                              0UL,
                              &signal_sync);
      if (result != VK_SUCCESS)
         return result;

      signal = (struct vk_sync_signal){
         .sync = signal_sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .signal_value = 0,
      };

      if (queue->next_job_wait_sync[stage]) {
         wait_syncs[wait_count++] = (struct vk_sync_wait){
            .sync = queue->next_job_wait_sync[stage],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }

      result = device->ws->ops->null_job_submit(device->ws,
                                                wait_syncs,
                                                wait_count,
                                                &signal);
      if (result != VK_SUCCESS) {
         vk_sync_destroy(&device->vk, signal_sync);
         return result;
      }

      if (queue->next_job_wait_sync[stage])
         vk_sync_destroy(&device->vk, queue->next_job_wait_sync[stage]);

      queue->next_job_wait_sync[stage] = signal_sync;
      queue->chain_copy_mask &= ~BITFIELD_BIT(stage);
   }

   return VK_SUCCESS;
}

static VkResult
pvr_process_event_cmd_set_or_reset(struct pvr_device *device,
                                   struct pvr_queue *queue,
                                   struct pvr_sub_cmd_event_set_reset *sub_cmd,
                                   const enum pvr_event_state new_event_state)
{
   /* Not PVR_JOB_TYPE_MAX since that also includes
    * PVR_JOB_TYPE_QUERY so no stage in the src mask.
    */
   struct vk_sync_wait waits[PVR_NUM_SYNC_PIPELINE_STAGES];
   struct vk_sync_signal signal;
   struct vk_sync *signal_sync;

   uint32_t wait_count = 0;
   VkResult result;

   assert(!(sub_cmd->wait_for_stage_mask & ~PVR_PIPELINE_STAGE_ALL_BITS));

   u_foreach_bit (stage, sub_cmd->wait_for_stage_mask) {
      if (!queue->last_job_signal_sync[stage])
         continue;

      waits[wait_count++] = (struct vk_sync_wait){
         .sync = queue->last_job_signal_sync[stage],
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = 0,
      };
   }

   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &signal_sync);
   if (result != VK_SUCCESS)
      return result;

   signal = (struct vk_sync_signal){
      .sync = signal_sync,
      .stage_mask = ~(VkPipelineStageFlags2)0,
      .signal_value = 0,
   };

   result =
      device->ws->ops->null_job_submit(device->ws, waits, wait_count, &signal);
   if (result != VK_SUCCESS) {
      vk_sync_destroy(&device->vk, signal_sync);
      return result;
   }

   if (sub_cmd->event->sync)
      vk_sync_destroy(&device->vk, sub_cmd->event->sync);

   sub_cmd->event->sync = signal_sync;
   sub_cmd->event->state = new_event_state;

   return VK_SUCCESS;
}

static inline VkResult
pvr_process_event_cmd_set(struct pvr_device *device,
                          struct pvr_queue *queue,
                          struct pvr_sub_cmd_event_set_reset *sub_cmd)
{
   return pvr_process_event_cmd_set_or_reset(device,
                                             queue,
                                             sub_cmd,
                                             PVR_EVENT_STATE_SET_BY_DEVICE);
}

static inline VkResult
pvr_process_event_cmd_reset(struct pvr_device *device,
                            struct pvr_queue *queue,
                            struct pvr_sub_cmd_event_set_reset *sub_cmd)
{
   return pvr_process_event_cmd_set_or_reset(device,
                                             queue,
                                             sub_cmd,
                                             PVR_EVENT_STATE_RESET_BY_DEVICE);
}

/**
 * \brief Process an event sub command of wait type.
 *
 * This sets up barrier syncobjs to create a dependency from the event syncobjs
 * onto the next job submissions.
 *
 * The barriers are setup by taking into consideration each event's dst stage
 * mask so this is in line with vkCmdWaitEvents2().
 *
 * \param[in] device                       Device to create the syncobjs on.
 * \param[in] sub_cmd                      Sub command to process.
 * \param[in,out] barriers                 Current barriers as input. Barriers
 *                                         for the next jobs as output.
 * \parma[in,out] per_cmd_buffer_syncobjs  Completion syncobjs for the command
 *                                         buffer being processed.
 */
static VkResult
pvr_process_event_cmd_wait(struct pvr_device *device,
                           struct pvr_queue *queue,
                           struct pvr_sub_cmd_event_wait *sub_cmd)
{
   uint32_t dst_mask = 0;
   VkResult result;

   STACK_ARRAY(struct vk_sync_wait, waits, sub_cmd->count + 1);
   if (!waits)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < sub_cmd->count; i++)
      dst_mask |= sub_cmd->wait_at_stage_masks[i];

   u_foreach_bit (stage, dst_mask) {
      struct vk_sync_signal signal;
      struct vk_sync *signal_sync;
      uint32_t wait_count = 0;

      for (uint32_t i = 0; i < sub_cmd->count; i++) {
         if (sub_cmd->wait_at_stage_masks[i] & BITFIELD_BIT(stage)) {
            waits[wait_count++] = (struct vk_sync_wait){
               .sync = sub_cmd->events[i]->sync,
               .stage_mask = ~(VkPipelineStageFlags2)0,
               .wait_value = 0,
            };
         }
      }

      if (!wait_count)
         continue;

      if (queue->next_job_wait_sync[stage]) {
         waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->next_job_wait_sync[stage],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }

      assert(wait_count <= (sub_cmd->count + 1));

      result = vk_sync_create(&device->vk,
                              &device->pdevice->ws->syncobj_type,
                              0U,
                              0UL,
                              &signal_sync);
      if (result != VK_SUCCESS)
         goto err_free_waits;

      signal = (struct vk_sync_signal){
         .sync = signal_sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .signal_value = 0,
      };

      result = device->ws->ops->null_job_submit(device->ws,
                                                waits,
                                                wait_count,
                                                &signal);
      if (result != VK_SUCCESS) {
         vk_sync_destroy(&device->vk, signal.sync);
         goto err_free_waits;
      }

      if (queue->next_job_wait_sync[stage])
         vk_sync_destroy(&device->vk, queue->next_job_wait_sync[stage]);

      queue->next_job_wait_sync[stage] = signal.sync;
      queue->chain_copy_mask &= ~BITFIELD_BIT(stage);
   }

   STACK_ARRAY_FINISH(waits);

   return VK_SUCCESS;

err_free_waits:
   STACK_ARRAY_FINISH(waits);

   return result;
}

static VkResult pvr_process_event_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_sub_cmd_event *sub_cmd)
{
   switch (sub_cmd->type) {
   case PVR_EVENT_TYPE_SET:
      return pvr_process_event_cmd_set(device, queue, &sub_cmd->set_reset);
   case PVR_EVENT_TYPE_RESET:
      return pvr_process_event_cmd_reset(device, queue, &sub_cmd->set_reset);
   case PVR_EVENT_TYPE_WAIT:
      return pvr_process_event_cmd_wait(device, queue, &sub_cmd->wait);
   case PVR_EVENT_TYPE_BARRIER:
      return pvr_process_event_cmd_barrier(device, queue, &sub_cmd->barrier);
   default:
      UNREACHABLE("Invalid event sub-command type.");
   };
}

struct pvr_suspended_data {
   struct pvr_rt_dataset **rts;
   bool frag_uses_atomic_ops;
   bool disable_compute_overlap;
   bool get_vis_results;
   const struct pvr_query_pool *query_pool;
};

static VkResult pvr_process_cmd_buffer(struct pvr_device *device,
                                       struct pvr_queue *queue,
                                       struct pvr_cmd_buffer *cmd_buffer,
                                       struct pvr_suspended_data *suspended_data)
{
   VkResult result;

   list_for_each_entry_safe (struct pvr_sub_cmd,
                             sub_cmd,
                             &cmd_buffer->sub_cmds,
                             link) {
      switch (sub_cmd->type) {
      case PVR_SUB_CMD_TYPE_GRAPHICS: {
         /* If the fragment job utilizes queries, for data integrity
          * it needs to wait for the query to be processed.
          */
         if (sub_cmd->gfx.has_query) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_QUERY_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;
         }

         if (sub_cmd->gfx.wait_on_previous_transfer) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_TRANSFER_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;
         }

         if (sub_cmd->is_resume) {
            sub_cmd->gfx.job.view_state.rt_datasets = suspended_data->rts;
            sub_cmd->gfx.job.frag_uses_atomic_ops |=
               suspended_data->frag_uses_atomic_ops;
            sub_cmd->gfx.job.disable_compute_overlap |=
               suspended_data->disable_compute_overlap;
            sub_cmd->gfx.job.get_vis_results |= suspended_data->get_vis_results;
            if (!sub_cmd->gfx.query_pool) {
               sub_cmd->gfx.query_pool = suspended_data->query_pool;
            } else if (suspended_data->query_pool &&
                       sub_cmd->gfx.query_pool != suspended_data->query_pool) {
               pvr_finishme(
                  "Emit a barrier between suspending and resuming jobs with different query pools");
            }
         }

         if (sub_cmd->is_suspend) {
            suspended_data->rts = sub_cmd->gfx.job.view_state.rt_datasets;
            suspended_data->frag_uses_atomic_ops =
               sub_cmd->gfx.job.frag_uses_atomic_ops;
            suspended_data->disable_compute_overlap =
               sub_cmd->gfx.job.disable_compute_overlap;
            suspended_data->get_vis_results = sub_cmd->gfx.job.get_vis_results;
            suspended_data->query_pool = sub_cmd->gfx.query_pool;
         } else {
            suspended_data->rts = NULL;
            suspended_data->frag_uses_atomic_ops = false;
            suspended_data->disable_compute_overlap = false;
            suspended_data->get_vis_results = false;
            suspended_data->query_pool = NULL;
         }

         assert(sub_cmd->gfx.job.view_state.rt_datasets);
         result =
            pvr_process_graphics_cmd(device, queue, cmd_buffer, &sub_cmd->gfx);
         break;
      }

      case PVR_SUB_CMD_TYPE_COMPUTE:
         result = pvr_process_compute_cmd(device, queue, &sub_cmd->compute);
         break;

      case PVR_SUB_CMD_TYPE_TRANSFER: {
         const bool serialize_with_frag = sub_cmd->transfer.serialize_with_frag;

         if (serialize_with_frag) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_TRANSFER_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;
         }

         result = pvr_process_transfer_cmds(device, queue, &sub_cmd->transfer);

         if (serialize_with_frag) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_TRANSFER_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
            };

            if (result != VK_SUCCESS)
               break;

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
         }

         break;
      }

      case PVR_SUB_CMD_TYPE_QUERY:
         result = pvr_process_query_cmd(device, queue, &sub_cmd->compute);
         break;

      case PVR_SUB_CMD_TYPE_EVENT:
         result = pvr_process_event_cmd(device, queue, &sub_cmd->event);
         break;

      default:
         mesa_loge("Unsupported sub-command type %d", sub_cmd->type);
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      if (result != VK_SUCCESS)
         return result;

      p_atomic_inc(&device->global_cmd_buffer_submit_count);
   }

   return VK_SUCCESS;
}

DEBUG_GET_ONCE_BOOL_OPTION(jt_submit_cpu_wait, "PVR_JT_SUBMIT_CPU_WAIT", false)
DEBUG_GET_ONCE_BOOL_OPTION(jt_submit_lean, "PVR_JT_SUBMIT_LEAN", true)
DEBUG_GET_ONCE_BOOL_OPTION(jt_submit_chain, "PVR_JT_SUBMIT_CHAIN", false)
DEBUG_GET_ONCE_NUM_OPTION(jt_submit_chain_mask, "PVR_JT_SUBMIT_CHAIN_MASK", 0)
DEBUG_GET_ONCE_NUM_OPTION(jt_submit_chain_dst, "PVR_JT_SUBMIT_CHAIN_DST", 31)

static uint32_t pvr_queue_collect_waits(struct pvr_queue *queue,
                                        uint32_t job_type_mask,
                                        uint32_t last_job_mask,
                                        struct vk_sync_wait *waits)
{
   const bool lean = debug_get_option_jt_submit_lean();
   bool chain_copy_added = false;
   uint32_t wait_count = 0;

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      if (!(job_type_mask & BITFIELD_BIT(i)))
         continue;

      if (queue->next_job_wait_sync[i]) {
         const bool is_copy =
            lean && (queue->chain_copy_mask & BITFIELD_BIT(i));

         if (!is_copy || !chain_copy_added) {
            waits[wait_count++] = (struct vk_sync_wait){
               .sync = queue->next_job_wait_sync[i],
               .stage_mask = ~(VkPipelineStageFlags2)0,
               .wait_value = 0,
            };
         }

         chain_copy_added |= is_copy;
      }

      if ((last_job_mask & BITFIELD_BIT(i)) &&
          queue->last_job_signal_sync[i]) {
         waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->last_job_signal_sync[i],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }
   }

   return wait_count;
}

static VkResult pvr_chain_last_submits_syncs(struct pvr_queue *queue,
                                              uint32_t job_type_mask,
                                              uint32_t dst_mask)
{
   struct pvr_device *device = queue->device;
   const bool lean = debug_get_option_jt_submit_lean();
   struct vk_sync *new_wait_syncs[PVR_JOB_TYPE_MAX] = { 0 };
   struct vk_sync_wait waits[PVR_JOB_TYPE_MAX * 2];
   struct vk_sync *all_sync;
   uint32_t wait_count;
   VkResult result;

   wait_count = pvr_queue_collect_waits(queue,
                                        BITFIELD_MASK(PVR_JOB_TYPE_MAX),
                                        job_type_mask,
                                        waits);
   if (!wait_count)
      return VK_SUCCESS;

   if (lean && queue->chain_sync) {
      all_sync = queue->chain_sync;
   } else {
      result = vk_sync_create(&device->vk,
                              &device->pdevice->ws->syncobj_type,
                              0U,
                              0UL,
                              &all_sync);
      if (result != VK_SUCCESS)
         return result;

      if (lean)
         queue->chain_sync = all_sync;
   }

   result = device->ws->ops->null_job_submit(
      device->ws,
      waits,
      wait_count,
      &(struct vk_sync_signal){
         .sync = all_sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .signal_value = 0,
      });
   if (result != VK_SUCCESS)
      goto out_destroy_all_sync;

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      struct vk_sync *dst_sync;

      if (!(dst_mask & BITFIELD_BIT(i)))
         continue;

      if (lean && queue->next_job_wait_sync[i]) {
         dst_sync = queue->next_job_wait_sync[i];
      } else {
         result = vk_sync_create(&device->vk,
                                 &device->pdevice->ws->syncobj_type,
                                 0U,
                                 0UL,
                                 &new_wait_syncs[i]);
         if (result != VK_SUCCESS)
            goto out_destroy_new_wait_syncs;

         dst_sync = new_wait_syncs[i];
      }

      result = device->ws->ops->null_job_submit(
         device->ws,
         &(struct vk_sync_wait){
            .sync = all_sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         },
         1,
         &(struct vk_sync_signal){
            .sync = dst_sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .signal_value = 0,
         });
      if (result != VK_SUCCESS)
         goto out_destroy_new_wait_syncs;
   }

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      if (!new_wait_syncs[i])
         continue;

      if (queue->next_job_wait_sync[i])
         vk_sync_destroy(&device->vk, queue->next_job_wait_sync[i]);

      queue->next_job_wait_sync[i] = new_wait_syncs[i];
   }

   queue->chain_copy_mask = dst_mask & BITFIELD_MASK(PVR_JOB_TYPE_MAX);

   if (!lean)
      vk_sync_destroy(&device->vk, all_sync);

   return VK_SUCCESS;

out_destroy_new_wait_syncs:
   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      if (new_wait_syncs[i])
         vk_sync_destroy(&device->vk, new_wait_syncs[i]);
   }

   queue->chain_copy_mask = 0;

out_destroy_all_sync:
   if (!lean)
      vk_sync_destroy(&device->vk, all_sync);

   return result;
}

static VkResult pvr_clear_last_submits_syncs(struct pvr_queue *queue)
{
   struct vk_sync_wait waits[PVR_JOB_TYPE_MAX * 2];
   uint32_t wait_count = 0;
   VkResult result;

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      if (queue->next_job_wait_sync[i]) {
         waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->next_job_wait_sync[i],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }

      if (queue->last_job_signal_sync[i]) {
         waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->last_job_signal_sync[i],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }
   }

   result = vk_sync_wait_many(&queue->device->vk,
                              wait_count,
                              waits,
                              VK_SYNC_WAIT_COMPLETE,
                              UINT64_MAX);

   if (result != VK_SUCCESS)
      return vk_error(queue, result);

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      if (queue->next_job_wait_sync[i]) {
         vk_sync_destroy(&queue->device->vk, queue->next_job_wait_sync[i]);
         queue->next_job_wait_sync[i] = NULL;
      }

      if (queue->last_job_signal_sync[i]) {
         vk_sync_destroy(&queue->device->vk, queue->last_job_signal_sync[i]);
         queue->last_job_signal_sync[i] = NULL;
      }
   }

   queue->chain_copy_mask = 0;

   return VK_SUCCESS;
}

static VkResult pvr_process_queue_signals(struct pvr_queue *queue,
                                          struct vk_sync_signal *signals,
                                          uint32_t signal_count,
                                          const struct vk_sync_wait *extra_waits,
                                          uint32_t extra_wait_count)
{
   struct pvr_device *device = queue->device;
   VkResult result = VK_SUCCESS;

   STACK_ARRAY(struct vk_sync_wait,
               signal_waits,
               PVR_JOB_TYPE_MAX * 2 + extra_wait_count);
   if (!signal_waits)
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t signal_idx = 0; signal_idx < signal_count; signal_idx++) {
      struct vk_sync_signal *signal = &signals[signal_idx];
      const enum pvr_pipeline_stage_bits signal_stage_src =
         pvr_stage_mask_src(signal->stage_mask);
      uint32_t wait_count;

      wait_count = pvr_queue_collect_waits(
         queue,
         (signal_stage_src | BITFIELD_BIT(PVR_JOB_TYPE_QUERY)) &
            BITFIELD_MASK(PVR_JOB_TYPE_MAX),
         (signal_stage_src | BITFIELD_BIT(PVR_JOB_TYPE_QUERY)) &
            BITFIELD_MASK(PVR_JOB_TYPE_MAX),
         signal_waits);

      for (uint32_t i = 0; i < extra_wait_count; i++)
         signal_waits[wait_count++] = extra_waits[i];

      result = device->ws->ops->null_job_submit(device->ws,
                                                signal_waits,
                                                wait_count,
                                                signal);
      if (result != VK_SUCCESS)
         break;
   }

   STACK_ARRAY_FINISH(signal_waits);

   return result;
}

static VkResult pvr_process_queue_waits(struct pvr_queue *queue,
                                        struct vk_sync_wait *waits,
                                        uint32_t wait_count)
{
   struct pvr_device *device = queue->device;
   VkResult result;

   STACK_ARRAY(struct vk_sync_wait, stage_waits, wait_count + 1);
   if (!stage_waits)
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      struct vk_sync_signal next_job_wait_signal_sync;
      struct vk_sync *new_wait_sync;
      uint32_t stage_wait_count = 0;

      for (uint32_t wait_idx = 0; wait_idx < wait_count; wait_idx++) {
         if (!(pvr_stage_mask_dst(waits[wait_idx].stage_mask) &
               BITFIELD_BIT(i))) {
            continue;
         }

         stage_waits[stage_wait_count++] = (struct vk_sync_wait){
            .sync = waits[wait_idx].sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = waits[wait_idx].wait_value,
         };
      }

      if (!stage_wait_count)
         continue;

      if (queue->next_job_wait_sync[i]) {
         stage_waits[stage_wait_count++] = (struct vk_sync_wait){
            .sync = queue->next_job_wait_sync[i],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }

      result = vk_sync_create(&device->vk,
                              &device->pdevice->ws->syncobj_type,
                              0U,
                              0UL,
                              &new_wait_sync);
      if (result != VK_SUCCESS)
         goto err_free_waits;

      next_job_wait_signal_sync = (struct vk_sync_signal){
         .sync = new_wait_sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .signal_value = 0,
      };

      result = device->ws->ops->null_job_submit(device->ws,
                                                stage_waits,
                                                stage_wait_count,
                                                &next_job_wait_signal_sync);
      if (result != VK_SUCCESS) {
         vk_sync_destroy(&device->vk, new_wait_sync);
         goto err_free_waits;
      }

      if (queue->next_job_wait_sync[i])
         vk_sync_destroy(&device->vk, queue->next_job_wait_sync[i]);

      queue->next_job_wait_sync[i] = new_wait_sync;
      queue->chain_copy_mask &= ~BITFIELD_BIT(i);
   }

   STACK_ARRAY_FINISH(stage_waits);

   return VK_SUCCESS;

err_free_waits:
   STACK_ARRAY_FINISH(stage_waits);

   return result;
}

static VkResult pvr_driver_queue_submit(struct vk_queue *queue,
                                        struct vk_queue_submit *submit)
{
   struct pvr_queue *driver_queue = container_of(queue, struct pvr_queue, vk);
   struct pvr_device *device = driver_queue->device;
   VkResult result;

   if (submit->command_buffer_count)
      PVR_PER_ARCH(jt_drawchk_submit)(submit->command_buffers,
                                      submit->command_buffer_count);

   if (debug_get_option_jt_submit_lean() &&
       !debug_get_option_jt_submit_cpu_wait() &&
       !submit->command_buffer_count && submit->signal_count) {
      return pvr_process_queue_signals(driver_queue,
                                       submit->signals,
                                       submit->signal_count,
                                       submit->waits,
                                       submit->wait_count);
   }

   if (debug_get_option_jt_submit_cpu_wait())
      result = pvr_clear_last_submits_syncs(driver_queue);
   else if (debug_get_option_jt_submit_chain())
      result = pvr_chain_last_submits_syncs(driver_queue,
                                            BITFIELD_MASK(PVR_JOB_TYPE_MAX),
                                            BITFIELD_MASK(PVR_JOB_TYPE_MAX));
   else if (debug_get_option_jt_submit_chain_mask())
      result = pvr_chain_last_submits_syncs(
         driver_queue,
         debug_get_option_jt_submit_chain_mask(),
         debug_get_option_jt_submit_chain_dst());
   else
      result = VK_SUCCESS;
   if (result != VK_SUCCESS)
      return result;

   if (submit->wait_count) {
      result = pvr_process_queue_waits(driver_queue,
                                       submit->waits,
                                       submit->wait_count);
      if (result != VK_SUCCESS)
         return result;
   }

   struct pvr_suspended_data suspended_data = {0};

   for (uint32_t i = 0U; i < submit->command_buffer_count; i++) {
      result = pvr_process_cmd_buffer(
         device,
         driver_queue,
         container_of(submit->command_buffers[i], struct pvr_cmd_buffer, vk),
         &suspended_data);
      if (result != VK_SUCCESS)
         return result;
   }

   assert(suspended_data.rts == NULL && "suspended graphics job never resumed");

   if (submit->command_buffer_count &&
       driver_queue->last_job_signal_sync[PVR_JOB_TYPE_TRANSFER] &&
       PVR_PER_ARCH(jt_copy_pending)(submit->command_buffers,
                                     submit->command_buffer_count)) {
      result = vk_sync_wait(&device->vk,
                            driver_queue->last_job_signal_sync[PVR_JOB_TYPE_TRANSFER],
                            0,
                            VK_SYNC_WAIT_COMPLETE,
                            UINT64_MAX);
      if (result != VK_SUCCESS)
         return result;
      PVR_PER_ARCH(jt_copy_verify)(submit->command_buffers,
                                   submit->command_buffer_count);
   }

   result = pvr_process_queue_signals(driver_queue,
                                      submit->signals,
                                      submit->signal_count,
                                      NULL,
                                      0);
   if (result != VK_SUCCESS)
      return result;

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(QueueBindSparse)(VkQueue _queue,
                                       uint32_t bindInfoCount,
                                       const VkBindSparseInfo *pBindInfo,
                                       VkFence fence)
{
   return VK_SUCCESS;
}
