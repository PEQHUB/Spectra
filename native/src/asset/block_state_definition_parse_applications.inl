int parse_quadrant(const json& o, const char* axis) {
    if (!o.contains(axis)) return 0;
    const auto& value = o.at(axis);
    if (!value.is_number_integer()
        || (value.is_number_unsigned()
            && value.get<std::uint64_t>() > std::uint64_t(std::numeric_limits<int>::max()))) {
        throw std::runtime_error(std::string("invalid blockstate rotation: ") + axis);
    }
    const auto degrees = value.get<std::int64_t>();
    if (degrees < std::numeric_limits<int>::min()
        || degrees > std::numeric_limits<int>::max() || degrees % 90 != 0) {
        throw std::runtime_error(std::string("invalid blockstate quadrant: ") + axis);
    }
    return int((degrees % 360 + 360) % 360);
}

ModelApplication parse_apply_object(const json& o) {
    if (!o.is_object() || !o.contains("model")) {
        throw std::runtime_error("blockstates apply entry missing \"model\"");
    }
    ModelApplication a;
    a.model = o.at("model").get<std::string>();
    a.x = parse_quadrant(o, "x");
    a.y = parse_quadrant(o, "y");
    a.z = parse_quadrant(o, "z");
    if (o.contains("uvlock")) a.uvlock = o.at("uvlock").get<bool>();
    return a;
}

std::uint32_t parse_weight(const json& o) {
    if (!o.is_object() || !o.contains("weight")) {
        return 1u;
    }
    const int parsed = o.at("weight").get<int>();
    return parsed > 0 ? static_cast<std::uint32_t>(parsed) : 1u;
}

// `apply` is a single object or a weighted array. Keep weighted arrays as grouped
// alternatives; the mesher selects one concrete alternative per block position.
std::vector<ModelApplication> parse_apply(const json& apply, std::uint32_t choice_group) {
    if (apply.is_array()) {
        if (apply.empty()) throw std::runtime_error("blockstates apply array is empty");
        std::vector<ModelApplication> applications;
        applications.reserve(apply.size());
        const std::uint32_t choice_count = static_cast<std::uint32_t>(apply.size());
        for (const json& entry : apply) {
            ModelApplication application = parse_apply_object(entry);
            application.weight = parse_weight(entry);
            if (choice_count > 1u) {
                application.choice_group = choice_group;
                application.choice_count = choice_count;
            }
            applications.push_back(std::move(application));
        }
        return applications;
    }
    return {parse_apply_object(apply)};
}

