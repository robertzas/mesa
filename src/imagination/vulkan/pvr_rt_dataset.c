/*
 * Copyright © 2023 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_rt_dataset.h"

#include <string.h>

#include "pvr_device.h"
#include "pvr_free_list.h"

#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/u_debug.h"
#include "vk_sync.h"

DEBUG_GET_ONCE_NUM_OPTION(jt_rt_cache, "PVR_JT_RT_CACHE", 32)

static void pvr_rt_rgn_headers_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(rt_dataset->rt_datas); i++)
      rt_dataset->rt_datas[i].rgn_headers_dev_addr = PVR_DEV_ADDR_INVALID;

   pvr_bo_free(rt_dataset->device, rt_dataset->rgn_headers_bo);
   rt_dataset->rgn_headers_bo = NULL;
}

void pvr_rt_mlist_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(rt_dataset->rt_datas); i++)
      rt_dataset->rt_datas[i].mlist_dev_addr = PVR_DEV_ADDR_INVALID;

   pvr_bo_free(rt_dataset->device, rt_dataset->mlist_bo);
   rt_dataset->mlist_bo = NULL;
}

void pvr_rt_mta_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   if (rt_dataset->mta_bo == NULL)
      return;

   for (uint32_t i = 0; i < ARRAY_SIZE(rt_dataset->rt_datas); i++)
      rt_dataset->rt_datas[i].mta_dev_addr = PVR_DEV_ADDR_INVALID;

   pvr_bo_free(rt_dataset->device, rt_dataset->mta_bo);
   rt_dataset->mta_bo = NULL;
}

void pvr_rt_datas_fini(struct pvr_rt_dataset *rt_dataset)
{
   pvr_rt_rgn_headers_data_fini(rt_dataset);
   pvr_rt_mlist_data_fini(rt_dataset);
   pvr_rt_mta_data_fini(rt_dataset);
}

void pvr_rt_tpc_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   pvr_bo_free(rt_dataset->device, rt_dataset->tpc_bo);
   rt_dataset->tpc_bo = NULL;
}

void pvr_rt_vheap_rtc_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   rt_dataset->rtc_dev_addr = PVR_DEV_ADDR_INVALID;

   pvr_bo_free(rt_dataset->device, rt_dataset->vheap_rtc_bo);
   rt_dataset->vheap_rtc_bo = NULL;
}

void pvr_render_target_dataset_destroy(struct pvr_rt_dataset *rt_dataset)
{
   struct pvr_device *device = rt_dataset->device;

   device->ws->ops->render_target_dataset_destroy(rt_dataset->ws_rt_dataset);

   for (uint32_t i = 0; i < ARRAY_SIZE(rt_dataset->frag_done); i++) {
      if (rt_dataset->frag_done[i])
         vk_sync_destroy(&device->vk, rt_dataset->frag_done[i]);
   }

   pvr_rt_datas_fini(rt_dataset);
   pvr_rt_tpc_data_fini(rt_dataset);
   pvr_rt_vheap_rtc_data_fini(rt_dataset);

   pvr_free_list_destroy(rt_dataset->local_free_list);

   vk_free(&device->vk.alloc, rt_dataset);
}

void pvr_rt_cache_init(struct pvr_device *device)
{
   int64_t max = debug_get_option_jt_rt_cache();

   simple_mtx_init(&device->rt_cache.mtx, mtx_plain);
   device->rt_cache.count = 0;
   device->rt_cache.max =
      CLAMP(max, 0, (int64_t)ARRAY_SIZE(device->rt_cache.entries));
}

void pvr_rt_cache_finish(struct pvr_device *device)
{
   for (uint32_t i = 0; i < device->rt_cache.count; i++)
      pvr_render_target_dataset_destroy(device->rt_cache.entries[i]);

   device->rt_cache.count = 0;
   simple_mtx_destroy(&device->rt_cache.mtx);
}

struct pvr_rt_dataset *pvr_rt_cache_take(struct pvr_device *device,
                                         uint32_t width,
                                         uint32_t height,
                                         uint32_t samples,
                                         uint32_t layers)
{
   struct pvr_rt_dataset *found = NULL;

   if (!device->rt_cache.max)
      return NULL;

   simple_mtx_lock(&device->rt_cache.mtx);

   for (uint32_t i = device->rt_cache.count; i-- > 0;) {
      struct pvr_rt_dataset *entry = device->rt_cache.entries[i];

      if (entry->width != width || entry->height != height ||
          entry->samples != samples || entry->layers != layers) {
         continue;
      }

      found = entry;
      memmove(&device->rt_cache.entries[i],
              &device->rt_cache.entries[i + 1],
              (device->rt_cache.count - i - 1) *
                 sizeof(device->rt_cache.entries[0]));
      device->rt_cache.count--;
      break;
   }

   simple_mtx_unlock(&device->rt_cache.mtx);

   return found;
}

void pvr_rt_cache_release(struct pvr_rt_dataset *rt_dataset)
{
   struct pvr_device *device = rt_dataset->device;
   struct pvr_rt_dataset *evicted = NULL;

   if (!device->rt_cache.max) {
      pvr_render_target_dataset_destroy(rt_dataset);
      return;
   }

   simple_mtx_lock(&device->rt_cache.mtx);

   if (device->rt_cache.count == device->rt_cache.max) {
      evicted = device->rt_cache.entries[0];
      memmove(&device->rt_cache.entries[0],
              &device->rt_cache.entries[1],
              (device->rt_cache.count - 1) *
                 sizeof(device->rt_cache.entries[0]));
      device->rt_cache.count--;
   }

   device->rt_cache.entries[device->rt_cache.count++] = rt_dataset;

   simple_mtx_unlock(&device->rt_cache.mtx);

   if (evicted)
      pvr_render_target_dataset_destroy(evicted);
}
