#include "tensorutils_cce.h"
using namespace ascrip;
#include "sapien_batch_pbr_shade_vec.h"

extern "C" __global__ __aicore__ void sapien_batch_pbr_shade(
    GM_ADDR triangles, GM_ADDR depth_in, GM_ADDR v4, GM_ADDR mat_f, GM_ADDR tri_meta,
    GM_ADDR te, GM_ADDR buf4, GM_ADDR mip_meta, GM_ADDR poses, GM_ADDR world_from_camera,
    GM_ADDR cameras, GM_ADDR lights, GM_ADDR ambient, GM_ADDR shadow_map, GM_ADDR light_vp,
    GM_ADDR rgb, GM_ADDR depth_out, GM_ADDR shade_status, GM_ADDR sample_status,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t pixels = tiling_data.pixels;
    const int32_t width = tiling_data.width;
    const int32_t height = tiling_data.height;
    const int32_t pixel_pitch = tiling_data.pixel_pitch;
    const int32_t blocks = tiling_data.blocks;
    const int32_t vertex_count = tiling_data.vertex_count;
    const int32_t triangle_count = tiling_data.triangle_count;
    const int32_t entity_count = tiling_data.entity_count;
    const int32_t ntex = tiling_data.ntex;
    const int32_t max_levels = tiling_data.max_levels;
    const int64_t atlas_texels = tiling_data.atlas_texels;
    const int32_t rgb_pitch = tiling_data.rgb_pitch;
    const int32_t views = tiling_data.views;
    const int32_t num_lights = tiling_data.num_lights;
    const int32_t feature_flags = tiling_data.feature_flags;
    const int32_t shadow_size = tiling_data.shadow_size;
    const int32_t shadow_light_idx = tiling_data.shadow_light_idx;
    const float shadow_bias = tiling_data.shadow_bias;
    const float shadow_strength = tiling_data.shadow_strength;
    if ASCEND_IS_AIV {
        sapien_batch_pbr_shade_vec(
            triangles, depth_in, v4, mat_f, tri_meta,
            te, buf4, mip_meta, poses, world_from_camera,
            cameras, lights, ambient, shadow_map, light_vp,
            rgb, depth_out, shade_status, sample_status,
            pixels, width, height, pixel_pitch, blocks,
            vertex_count, triangle_count, entity_count, ntex, max_levels,
            atlas_texels, rgb_pitch, views, num_lights, feature_flags,
            shadow_size, shadow_light_idx, shadow_bias, shadow_strength, workspace);
    }
}
