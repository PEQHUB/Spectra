#ifndef NATIVE_RENDERER_SCENE_SECTION_KEY_H
#define NATIVE_RENDERER_SCENE_SECTION_KEY_H

#include <string_view>

namespace renderer::scene {

bool parse_section_key(std::string_view section_key, int& section_x, int& section_y, int& section_z);

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_SECTION_KEY_H
