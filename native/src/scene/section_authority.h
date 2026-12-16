#pragma once

#include <string>
#include <string_view>

namespace renderer::scene {

enum class SectionAuthority {
    CompiledOracle,
    NativePalette,
    Reject,
};

enum class SectionSourcePath {
    CompiledOracle,
    NativePalette,
};

struct SectionAuthorityDecision {
    SectionAuthority authority = SectionAuthority::Reject;
    SectionSourcePath source = SectionSourcePath::CompiledOracle;
    bool product_proxy_admit = false;
    bool diagnostic_only = false;
    std::string product_section_key;
    std::string diagnostic_section_key;
};

const char* section_authority_name(SectionAuthority authority);
const char* section_source_path_name(SectionSourcePath source);

SectionAuthority product_section_authority();

SectionAuthorityDecision decide_section_authority(
    std::string_view section_key,
    SectionSourcePath source,
    SectionAuthority authority);

}  // namespace renderer::scene
