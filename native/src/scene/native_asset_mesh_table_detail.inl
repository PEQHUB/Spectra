#pragma once

namespace detail {

inline bool is_unrotated_application(const asset::ModelApplication& application) {
    return asset::model_application_is_identity(application);
}

inline bool application_has_weighted_choice(
    const asset::ModelApplication& application) {
    return application.choice_group != 0u && application.choice_count > 1u;
}

inline bool applications_have_weighted_choices(
    const std::vector<asset::ModelApplication>& applications) {
    return std::any_of(
        applications.begin(),
        applications.end(),
        application_has_weighted_choice);
}

inline std::string application_quad_key(
    const asset::ModelApplication& application) {
    std::string key = application.model;
    key.push_back('|');
    key += std::to_string(application.x);
    key.push_back('|');
    key += std::to_string(application.y);
    key.push_back('|');
    key += std::to_string(application.z);
    key.push_back('|');
    key.push_back(application.uvlock ? '1' : '0');
    return key;
}

}  // namespace detail
