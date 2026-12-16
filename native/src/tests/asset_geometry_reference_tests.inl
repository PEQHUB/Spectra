struct V3 {
    float x, y, z;
};

V3 vertex(const BakedQuad& q, int i) {
    return {q.vertices[i].position[0], q.vertices[i].position[1], q.vertices[i].position[2]};
}
V3 sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V3 normalize(V3 a) {
    const float len = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    return len > 0.0f ? V3{a.x / len, a.y / len, a.z / len} : a;
}
bool approx(float a, float b) { return std::fabs(a - b) < 1e-4f; }
bool approx3(V3 a, float x, float y, float z) { return approx(a.x, x) && approx(a.y, y) && approx(a.z, z); }

BlockModelFace texface(const char* tex) {
    BlockModelFace f;
    f.texture = tex;
    return f;
}

// The set of (u,v) corner pairs the quad's 4 vertices carry.
std::set<std::pair<int, int>> uv_corner_set(const BakedQuad& q) {
    std::set<std::pair<int, int>> s;
    for (int i = 0; i < 4; ++i) {
        s.insert({static_cast<int>(std::lround(q.vertices[i].uv[0] * 1000.0f)),
                  static_cast<int>(std::lround(q.vertices[i].uv[1] * 1000.0f))});
    }
    return s;
}

std::map<CubeFace, BakedQuad> by_face(const std::vector<BakedQuad>& quads) {
    std::map<CubeFace, BakedQuad> m;
    for (const auto& q : quads) m.emplace(q.face, q);
    return m;
}

// Compare per-position UVs with actual engine functions, not just corner sets.
void test_engine_face_uv_reference(const char* path) {
    std::ifstream stream(path,std::ios::binary);
    const auto integer = [&]() {
        unsigned char bytes[4];
        if (!stream.read(reinterpret_cast<char*>(bytes),4)) throw std::runtime_error("truncated face reference");
        return std::uint32_t(bytes[0]) | std::uint32_t(bytes[1])<<8 | std::uint32_t(bytes[2])<<16 | std::uint32_t(bytes[3])<<24;
    };
    const auto floating = [&]() { return std::bit_cast<float>(integer()); };
    if (integer() != 0x52325556 || integer() != 1) throw std::runtime_error("invalid face reference");
    const auto count = integer();
    if (count != 336) throw std::runtime_error("incomplete face reference coverage");
    int failed = 0;
    for (std::uint32_t sample = 0; sample < count; ++sample) {
        BlockModelElement element;
        for (auto& x : element.from) x = floating();
        for (auto& x : element.to) x = floating();
        const auto face_index = integer();
        if (face_index >= 6) throw std::runtime_error("invalid reference face");
        const auto face = static_cast<CubeFace>(face_index);
        BlockModelFace material; material.texture = "minecraft:block/oracle";
        material.uv_explicit = integer() != 0;
        for (auto& uv : material.uv) uv = floating();
        material.rotation = static_cast<int>(integer());
        std::array<std::array<float,5>,4> expected;
        for (auto& vertex : expected) for (auto& value : vertex) value = floating();
        element.faces.emplace(face,material);
        ResolvedBlockModel model; model.elements.push_back(element);
        const auto baked = bake_block_model(model);
        bool matches = baked.size() == 1;
        if (matches) for (const auto& vertex : baked[0].vertices) {
            bool found = false;
            for (const auto& reference : expected) {
                if (vertex.position[0] == reference[0] && vertex.position[1] == reference[1]
                    && vertex.position[2] == reference[2]) {
                    found = vertex.uv[0] == reference[3] && vertex.uv[1] == reference[4]; break;
                }
            }
            matches = matches && found;
        }
        if (!matches) {
            if (failed < 6) std::printf("Engine UV mismatch: sample=%u face=%u explicit=%d rotation=%d\n",
                sample,face_index,material.uv_explicit,material.rotation);
            ++failed;
        }
    }
    check(failed == 0,"per-position UVs match all 336 engine face/default/explicit/flipped/rotation cases");
    if (stream.peek() != std::char_traits<char>::eof()) throw std::runtime_error("extra face reference bytes");
    std::printf("Face UV engine oracle: %u samples, %d mismatches\n",count,failed);
}
