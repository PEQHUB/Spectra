// Included inside renderer::asset after the private compiled lookup definitions.
std::optional<std::string> ResourcePackStack::load_model_json(const std::string& model_id) const {
    return read_text(resource_relative_path("models", model_id, "json"));
}

std::optional<std::string> ResourcePackStack::load_blockstates_json(const std::string& block_name) const {
    return read_text(resource_relative_path("blockstates", block_name, "json"));
}

std::optional<std::vector<std::uint8_t>> ResourcePackStack::load_texture_png(
    const std::string& texture_id) const {
    return read_bytes(resource_relative_path("textures", texture_id, "png"));
}

std::shared_ptr<const std::vector<std::uint8_t>> ResourcePackStack::load_texture_png_shared(
    const std::string& texture_id) const {
    return read_bytes_shared(resource_relative_path("textures", texture_id, "png"));
}

bool ResourcePackStack::texture_from_radser2_materials(const std::string& texture_id) const {
    const LocatedAsset asset = locate_cached(resource_relative_path("textures", texture_id, "png"));
    return asset.bytes && asset.radser2_materials;
}

ModelSource ResourcePackStack::model_source() const {
    return [this](const std::string& model_id) { return load_model_json(model_id); };
}

ModelSource ResourcePackStack::blockstates_source() const {
    return [this](const std::string& block_name) { return load_blockstates_json(block_name); };
}

