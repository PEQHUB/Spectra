void test_variant_keys_and_model_quadrants() {
    // parse_variant_key
    {
        check(parse_variant_key("").empty(), "variant key: empty -> no props");
        const auto a = parse_variant_key("axis=y");
        check(a.size() == 1 && a.at("axis") == "y", "variant key: single pair");
        const auto b = parse_variant_key("facing=north,half=top");
        check(b.size() == 2 && b.at("facing") == "north" && b.at("half") == "top",
              "variant key: two pairs");
    }

    const auto valid = select_model_applications(
        R"({"variants":{"":{"model":"block/oracle","x":-90,"y":450,"z":180,"uvlock":true}}})", {});
    check(valid.size() == 1 && valid[0].x == 270 && valid[0].y == 90
        && valid[0].z == 180 && valid[0].uvlock, "XYZ quadrants normalize like engine");
    for (const char* axis : {"x", "y", "z"}) {
        bool rejected = false;
        try {
            select_model_applications(std::string("{\"variants\":{\"\":{\"model\":\"block/oracle\",\"")
                + axis + "\":45}}}", {});
        } catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "non-quadrant model rotations fail explicitly");
    }
}
