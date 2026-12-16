MinecraftFrameFactsDispatchResult dispatch_minecraft_frame_facts_packet(
    const std::uint8_t* raw,
    const R2PacketHeader& header) {
    const std::uint8_t* payload = raw + header.headerBytes;
    const R2MinecraftFrameFacts facts = renderer::seam::packet_copy_from<R2MinecraftFrameFacts>(payload);
    g_minecraft_frame_pose_facts.admit(facts);

    const char* next_content_mode = [&]() -> const char* {
        switch (facts.contentMode) {
            case R2_MC_CONTENT_WORLD:
                return "WORLD";
            case R2_MC_CONTENT_SCREEN:
                return "SCREEN";
            case R2_MC_CONTENT_LOADING_OVERLAY:
                return "LOADING_OVERLAY";
            case R2_MC_CONTENT_DIAGNOSTIC:
                return "DIAGNOSTIC";
            default:
                return "UNKNOWN";
        }
    }();
    if (g_frame_content_mode_code != facts.contentMode
        || g_frame_content_reason_hash != facts.contentReasonHash) {
        g_frame_content_mode_code = facts.contentMode;
        g_frame_content_reason_hash = facts.contentReasonHash;
        g_frame_content_mode = next_content_mode;
        g_frame_content_reason =
            "facts-reason-hash:" + std::to_string(facts.contentReasonHash);
        log_line(
            "NATIVE_RENDERER_FRAME_CONTENT mode=" + g_frame_content_mode
            + " reason=" + g_frame_content_reason
            + " source=minecraft-frame-facts");
    }

    MinecraftFrameFactsDispatchResult result{};
    result.admitted = true;
    result.action = "admit-minecraft-frame-facts";
    result.frame_id = facts.frameId;
    result.missing_required_facts_mask = facts.missingRequiredFactsMask;
    return result;
}

