// Independent pinned-engine fixture; generated only by the offline Java oracle.
void test_engine_model_application_reference(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    const auto integer = [&]() {
        unsigned char bytes[4];
        if (!stream.read(reinterpret_cast<char*>(bytes), 4)) {
            throw std::runtime_error("missing/truncated model-state reference");
        }
        return std::uint32_t(bytes[0]) | std::uint32_t(bytes[1]) << 8
            | std::uint32_t(bytes[2]) << 16 | std::uint32_t(bytes[3]) << 24;
    };
    const auto floating = [&]() { return std::bit_cast<float>(integer()); };
    if (integer() != 0x52325446 || integer() != 1) {
        throw std::runtime_error("invalid model-state reference");
    }
    const auto count = integer();
    if (count != 27648) throw std::runtime_error("incomplete model-state reference");
    int failed = 0;
    for (std::uint32_t sample = 0; sample < count; ++sample) {
        BlockModelElement element;
        for (auto& v : element.from) v = floating();
        for (auto& v : element.to) v = floating();
        const auto source_face = integer();
        if (source_face >= 6) throw std::runtime_error("invalid model-state face");
        BlockModelFace material; material.texture = "minecraft:block/oracle";
        material.uv_explicit = integer() != 0;
        for (auto& uv : material.uv) uv = floating();
        material.rotation = int(integer());
        material.cullface = static_cast<CubeFace>(source_face);
        renderer::asset::ModelApplication application;
        application.x = int(integer()); application.y = int(integer());
        application.z = int(integer()); application.uvlock = integer() != 0;
        std::array<float, 3> normal;
        for (auto& v : normal) v = floating();
        const auto final_face = integer();
        if (final_face >= 6) throw std::runtime_error("invalid transformed face");
        std::array<std::array<float, 5>, 4> expected;
        for (auto& vertex : expected) for (auto& v : vertex) v = floating();
        element.faces.emplace(static_cast<CubeFace>(source_face), material);
        ResolvedBlockModel model; model.elements.push_back(element);
        auto baked = bake_block_model(model);
        renderer::asset::apply_model_application_transform(baked, application);
        bool matches = baked.size() == 1;
        if (matches) {
            matches = baked[0].face == static_cast<CubeFace>(final_face)
                && baked[0].cullface == static_cast<CubeFace>(final_face);
            for (int axis = 0; axis < 3; ++axis) {
                matches &= std::fabs(baked[0].normal[axis] - normal[axis]) < 2e-6f;
            }
            for (const auto& vertex : baked[0].vertices) {
                bool found = false;
                for (const auto& reference : expected) {
                    if (std::fabs(vertex.position[0] - reference[0]) < 2e-5f
                        && std::fabs(vertex.position[1] - reference[1]) < 2e-5f
                        && std::fabs(vertex.position[2] - reference[2]) < 2e-5f) {
                        found = std::fabs(vertex.uv[0] - reference[3]) < 2e-6f
                            && std::fabs(vertex.uv[1] - reference[4]) < 2e-6f;
                        break;
                    }
                }
                matches &= found;
            }
        }
        if (!matches) {
            if (failed < 6) std::printf("Model-state mismatch: sample=%u face=%u x=%d y=%d z=%d uvlock=%d\n",
                sample, source_face, application.x, application.y, application.z, int(application.uvlock));
            ++failed;
        }
    }
    check(failed == 0, "engine model-state positions/UV-lock/normals/cull directions match");
    if (stream.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("extra model-state reference bytes");
    }
    std::printf("Model-state engine oracle: %u samples, %d mismatches\n", count, failed);
}
