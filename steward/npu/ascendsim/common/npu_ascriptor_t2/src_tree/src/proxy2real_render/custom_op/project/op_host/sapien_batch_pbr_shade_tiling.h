#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SapienBatchPbrShadeTilingData)
  TILING_DATA_FIELD_DEF(int32_t, pixels);
  TILING_DATA_FIELD_DEF(int32_t, width);
  TILING_DATA_FIELD_DEF(int32_t, height);
  TILING_DATA_FIELD_DEF(int32_t, pixel_pitch);
  TILING_DATA_FIELD_DEF(int32_t, blocks);
  TILING_DATA_FIELD_DEF(int32_t, vertex_count);
  TILING_DATA_FIELD_DEF(int32_t, triangle_count);
  TILING_DATA_FIELD_DEF(int32_t, entity_count);
  TILING_DATA_FIELD_DEF(int32_t, ntex);
  TILING_DATA_FIELD_DEF(int32_t, max_levels);
  TILING_DATA_FIELD_DEF(int64_t, atlas_texels);
  TILING_DATA_FIELD_DEF(int32_t, rgb_pitch);
  TILING_DATA_FIELD_DEF(int32_t, views);
  TILING_DATA_FIELD_DEF(int32_t, num_lights);
  TILING_DATA_FIELD_DEF(int32_t, feature_flags);
  TILING_DATA_FIELD_DEF(int32_t, shadow_size);
  TILING_DATA_FIELD_DEF(int32_t, shadow_light_idx);
  TILING_DATA_FIELD_DEF(float, shadow_bias);
  TILING_DATA_FIELD_DEF(float, shadow_strength);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SapienBatchPbrShade, SapienBatchPbrShadeTilingData)
}
