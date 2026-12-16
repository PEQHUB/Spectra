#pragma once

#include "world_rt_frame_constants.h"
#include <r2/r2_packet.h>

namespace renderer::frame {

WorldRtMinecraftFrameFactsInput build_world_rt_minecraft_frame_facts_input(
    const R2MinecraftFrameFacts* facts);

}  // namespace renderer::frame
