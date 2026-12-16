#include "section_authority.h"

namespace renderer::scene {

namespace {

std::string diagnostic_key_for(SectionSourcePath source, std::string_view section_key) {
    std::string key = "diag/";
    key += section_source_path_name(source);
    key += "/";
    key.append(section_key.begin(), section_key.end());
    return key;
}

bool source_matches_authority(SectionSourcePath source, SectionAuthority authority) {
    switch (authority) {
    case SectionAuthority::CompiledOracle:
        return source == SectionSourcePath::CompiledOracle;
    case SectionAuthority::NativePalette:
        return source == SectionSourcePath::NativePalette;
    case SectionAuthority::Reject:
        return false;
    }
    return false;
}

}  // namespace

const char* section_authority_name(SectionAuthority authority) {
    switch (authority) {
    case SectionAuthority::CompiledOracle:
        return "compiled-oracle";
    case SectionAuthority::NativePalette:
        return "native-palette";
    case SectionAuthority::Reject:
        return "reject";
    }
    return "reject";
}

const char* section_source_path_name(SectionSourcePath source) {
    switch (source) {
    case SectionSourcePath::CompiledOracle:
        return "compiled-oracle";
    case SectionSourcePath::NativePalette:
        return "native-palette";
    }
    return "reject";
}

SectionAuthority product_section_authority() {
    return SectionAuthority::NativePalette;
}

SectionAuthorityDecision decide_section_authority(
    std::string_view section_key,
    SectionSourcePath source,
    SectionAuthority authority) {
    SectionAuthorityDecision decision{};
    decision.authority = authority;
    decision.source = source;
    decision.product_section_key.assign(section_key.begin(), section_key.end());

    if (section_key.empty() || authority == SectionAuthority::Reject) {
        decision.authority = SectionAuthority::Reject;
        decision.diagnostic_section_key = diagnostic_key_for(source, section_key);
        return decision;
    }

    if (source_matches_authority(source, authority)) {
        decision.product_proxy_admit = true;
        return decision;
    }

    decision.diagnostic_only = true;
    decision.diagnostic_section_key = diagnostic_key_for(source, section_key);
    return decision;
}

}  // namespace renderer::scene
