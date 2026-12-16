#include "scene/section_authority.h"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_compiled_oracle_admits_compiled_path() {
    const renderer::scene::SectionAuthorityDecision decision =
        renderer::scene::decide_section_authority(
            "1,2,-3",
            renderer::scene::SectionSourcePath::CompiledOracle,
            renderer::scene::SectionAuthority::CompiledOracle);

    require(decision.product_proxy_admit, "compiled authority should admit compiled source");
    require(!decision.diagnostic_only, "compiled authority should not diagnose compiled source");
    require(decision.product_section_key == "1,2,-3", "compiled authority keeps product key");
    require(decision.diagnostic_section_key.empty(), "compiled authority has no diagnostic key");
    require(
        std::string(renderer::scene::section_authority_name(decision.authority)) == "compiled-oracle",
        "compiled authority name");
}

void test_compiled_oracle_routes_palette_to_diagnostic_namespace() {
    const renderer::scene::SectionAuthorityDecision decision =
        renderer::scene::decide_section_authority(
            "1,2,-3",
            renderer::scene::SectionSourcePath::NativePalette,
            renderer::scene::SectionAuthority::CompiledOracle);

    require(!decision.product_proxy_admit, "compiled authority should not admit palette source");
    require(decision.diagnostic_only, "compiled authority should route palette source to diagnostics");
    require(decision.product_section_key == "1,2,-3", "palette diagnostic preserves product key");
    require(
        decision.diagnostic_section_key == "diag/native-palette/1,2,-3",
        "palette diagnostic namespace");
}

void test_native_palette_authority_reverses_routes() {
    const renderer::scene::SectionAuthorityDecision palette =
        renderer::scene::decide_section_authority(
            "1,2,-3",
            renderer::scene::SectionSourcePath::NativePalette,
            renderer::scene::SectionAuthority::NativePalette);
    const renderer::scene::SectionAuthorityDecision compiled =
        renderer::scene::decide_section_authority(
            "1,2,-3",
            renderer::scene::SectionSourcePath::CompiledOracle,
            renderer::scene::SectionAuthority::NativePalette);

    require(palette.product_proxy_admit, "native-palette authority should admit palette source");
    require(!palette.diagnostic_only, "native-palette source should not be diagnostic under native authority");
    require(!compiled.product_proxy_admit, "native-palette authority should not admit compiled source");
    require(compiled.diagnostic_only, "native-palette authority diagnoses compiled source");
    require(
        compiled.diagnostic_section_key == "diag/compiled-oracle/1,2,-3",
        "compiled diagnostic namespace under native-palette authority");
}

void test_product_authority_is_native_palette() {
    require(
        renderer::scene::product_section_authority()
            == renderer::scene::SectionAuthority::NativePalette,
        "product authority is native-palette");

    const renderer::scene::SectionAuthorityDecision palette =
        renderer::scene::decide_section_authority(
            "1,2,-3",
            renderer::scene::SectionSourcePath::NativePalette,
            renderer::scene::product_section_authority());

    require(palette.product_proxy_admit, "product authority admits native-palette source");
    require(!palette.diagnostic_only, "product authority does not route native-palette to diagnostics");
}

void test_reject_authority_admits_nothing() {
    const renderer::scene::SectionAuthorityDecision decision =
        renderer::scene::decide_section_authority(
            "1,2,-3",
            renderer::scene::SectionSourcePath::CompiledOracle,
            renderer::scene::SectionAuthority::Reject);

    require(!decision.product_proxy_admit, "reject authority should not admit product proxy");
    require(!decision.diagnostic_only, "reject authority should not create diagnostic route");
    require(
        std::string(renderer::scene::section_authority_name(decision.authority)) == "reject",
        "reject authority name");
}

}  // namespace

int main() {
    try {
        test_compiled_oracle_admits_compiled_path();
        test_compiled_oracle_routes_palette_to_diagnostic_namespace();
        test_native_palette_authority_reverses_routes();
        test_product_authority_is_native_palette();
        test_reject_authority_admits_nothing();
    } catch (const std::exception& error) {
        std::cerr << "section_authority_tests failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "section_authority_tests passed\n";
    return 0;
}
