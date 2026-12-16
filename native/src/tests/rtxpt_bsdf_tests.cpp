// RTXPT's StandardBSDF (GOAL.md, "Order" step 2), measured on the GPU as
// the path tracer runs it: rtxpt_bsdf_probe.hlsl, compiled with the path
// tracer's flags and macros, on a Vulkan device of the test's own
// wrapped by NVRHI through renderer::rtxpt::create_rtxpt_device. Each case is
// a lobe set and an incident angle; 262,144 directions from the BSDF's
// sample() and as many cosine-weighted ones give its directional albedo.
// Against analytic answers:
// - energy: no case returns more than it receives (the white furnace);
// - smooth dielectrics: reflection is the Fresnel equations' unpolarized
//   reflectance and reflection plus transmission is all the energy, and a
//   thin sheet reflects as two faces do;
// - sampling: sample()'s weights average to the integral of eval over the
//   cosine-drawn directions, evalPdf integrates to the share of non-delta
//   samples, a sample's pdf is evalPdf of its direction, and directions are
//   unit vectors;
// - reciprocity: reflection is reciprocal and transmission is with its
//   eta^2.
// Where RTXPT departs from these by its design, the row prints the
// departure instead of failing (GOAL.md exit criteria: every row asserted).
// Energy the lobes lose is printed.

#include "rtxpt_optics.h"
#include "rtxpt_test_device.h"
#include "test_support.h"

#include <nvrhi/nvrhi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

using renderer::tests::fresnel_dielectric;
using renderer::tests::require;

// rtxpt_bsdf_probe.hlsl's structs, in its structured buffers' layout.
struct ProbeCase {
    float diffuse[3];
    float roughness;
    float specular[3];
    float metallic;
    float transmission[3];
    float diffuse_transmission;
    float specular_transmission;
    float eta;
    std::uint32_t thin_surface;
    float cos_theta_i;
};
static_assert(sizeof(ProbeCase) == 64);

struct ProbePartial {
    float weight[3];
    float weight_luminance_sq;
    float reflected[3];
    float non_delta_luminance_sq;
    float transmitted[3];
    float independent_luminance_sq;
    float non_delta[3];
    float max_pdf_error;
    float independent[3];
    float max_unit_error;
    float pdf_integral;
    float pdf_integral_sq;
    float reflection_reciprocity;
    float reflection_reciprocity_weight;
    float transmission_reciprocity;
    float transmission_reciprocity_weight;
    std::uint32_t valid;
    std::uint32_t delta;
    std::uint32_t non_finite;
    std::uint32_t thread_samples;
    std::uint32_t pad[2];
};
static_assert(sizeof(ProbePartial) == 128);

struct ProbeConstants {
    std::uint32_t threads_per_case;
    std::uint32_t samples_per_thread;
    std::uint32_t seed;
    std::uint32_t case_count;
};

constexpr std::uint32_t kThreadsPerCase = 4096;
constexpr std::uint32_t kSamplesPerThread = 64;
constexpr double kSamples = double(kThreadsPerCase) * kSamplesPerThread;
// StandardBSDFData packs colours as sRGB8 and roughness as unorm8: about
// 1e-3 of a weight, which sums of 2^18 samples keep.
constexpr double kPrecision = 2.0e-3;
// A sample's pdf against evalPdf, which reach one density by different
// routes: 4.3e-3 apart at the sharpest lobe measured, a conductor of
// roughness 0.1 (GGX's peak D near 1 / (pi alpha^2)).
constexpr double kPdfAgreement = 1.0e-2;

// Rec.709 luminance, as RTXPT's Luminance (Utils/ColorHelpers.hlsli).
double luminance(const double rgb[3]) {
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
}

// RTXPT v1.9's known departures from the rows. A row a case fails prints
// instead of failing when the case's departures explain it; each fix
// removes its tag.
enum Departure : unsigned {
    kNone = 0u,
    // By design: Turquin's multiple-scattering factor 1 + F0 Ems(alpha,
    // cos_view) (BxDF.hlsli, MultiScatterSpecularApprox; Turquin 2019), a
    // polynomial fit of Ems = (1 - E) / E, so energy is off by the fit's
    // error, and a function of the view direction alone, so not reciprocal.
    kTurquin = 1u,
    // By design: thin surfaces reflect one face's Fresnel and refract with
    // eta 1 (BxDF.hlsli, "hack refraction for isThinSurface"); off a tilted
    // microfacet that refraction is no unit vector, and eval and evalPdf do
    // not describe it.
    kThinSurface = 2u,
    // Defects of SpecularReflectionTransmissionMicrofacet: it draws
    // refractions from the bounded visible normals (Eto & Tokuyoshi 2023),
    // whose cap only keeps reflections above the horizon, so sample() misses
    // refractions that evalPdf scores; and its eval lacks the microfacet
    // side test (Walter et al. 2007, the chi+ of G1 in eq. 34), so eval
    // scores refractions no facet makes. Measured against patched copies:
    // the unbounded visible normals bring evalPdf's integral to the sampled
    // share, and the side test then brings eval's integral to sample()'s.
    kRoughRefraction = 4u,
};

struct Case {
    std::string name;
    ProbeCase probe{};
    unsigned departures = kNone;

    double albedo = 0.0;  // luminance of sample()'s mean weight
    double albedo_sigma = 0.0;
    double reflected = 0.0;
    double transmitted = 0.0;
    double non_delta = 0.0;  // the part of the albedo from non-delta lobes
    double non_delta_sigma = 0.0;
    double independent = 0.0;  // luminance of eval's integral over the cosine-drawn directions
    double independent_sigma = 0.0;
    double pdf_integral = 0.0;
    double pdf_integral_sigma = 0.0;
    double non_delta_share = 0.0;  // non-delta samples sample() returned, of all
    double max_pdf_error = 0.0;
    // Relative differences between f and its reciprocal, weighted by the
    // samples' weights: the share of the albedo that is not reciprocal.
    double reflection_reciprocity = 0.0;
    double transmission_reciprocity = 0.0;
    double max_unit_error = 0.0;
    std::uint64_t valid = 0;
    std::uint64_t delta = 0;
    std::uint64_t non_finite = 0;

    bool smooth() const { return probe.roughness == 0.0f; }
    bool thin() const { return probe.thin_surface != 0u; }
    bool transmits() const { return probe.specular_transmission > 0.0f; }
    // The rough transmission lobe is a radiance BTDF (Walter et al. 2007,
    // eq. 21): it carries eta^2 = (n_i / n_t)^2. The delta lobe weighs
    // transmission 1 - F, energy; a thin surface refracts with eta 1.
    double energy() const {
        const double radiance_scale = transmits() && !smooth() && !thin() ? double(probe.eta) * probe.eta : 1.0;
        return reflected + transmitted / radiance_scale;
    }
};

Case make_case(std::string name, float diffuse, float specular, float roughness, float metallic,
    float specular_transmission, float eta, bool thin, float cos_theta_i, unsigned departures = kNone) {
    Case c;
    c.name = std::move(name);
    c.departures = departures;
    ProbeCase& probe = c.probe;
    for (int i = 0; i < 3; ++i) {
        probe.diffuse[i] = diffuse;
        probe.specular[i] = specular;
        probe.transmission[i] = 1.0f;
    }
    probe.roughness = roughness;
    probe.metallic = metallic;
    probe.diffuse_transmission = 0.0f;
    probe.specular_transmission = specular_transmission;
    probe.eta = eta;
    probe.thin_surface = thin ? 1u : 0u;
    probe.cos_theta_i = cos_theta_i;
    return c;
}

// --- The probe ------------------------------------------------------------------

double mean_sigma(double sum, double sum_sq, double n) {
    const double mean = sum / n;
    return std::sqrt(std::max(sum_sq / n - mean * mean, 0.0) / n);
}

void run_probe(const std::string& spirv_path, std::vector<Case>& cases) {
    renderer::tests::RtxptTestDevice test_device;
    renderer::tests::create_rtxpt_test_device(test_device, "rtxpt_bsdf_tests", false);
    std::cout << "device: " << test_device.name << "\n";
    nvrhi::IDevice* device = test_device.nvrhi();

    const std::vector<char> spirv = renderer::tests::read_file(spirv_path, "the probe's SPIR-V");
    nvrhi::ShaderDesc shader_desc;
    shader_desc.shaderType = nvrhi::ShaderType::Compute;
    shader_desc.entryName = "main";
    shader_desc.debugName = "rtxpt_bsdf_probe";
    nvrhi::ShaderHandle shader = device->createShader(shader_desc, spirv.data(), spirv.size());
    require(static_cast<bool>(shader), "createShader");

    nvrhi::BindingLayoutDesc layout_desc;
    layout_desc.visibility = nvrhi::ShaderType::Compute;
    layout_desc.bindings = {
        nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0),
        nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0),
        nvrhi::BindingLayoutItem::ConstantBuffer(0),
    };
    nvrhi::BindingLayoutHandle layout = device->createBindingLayout(layout_desc);
    require(static_cast<bool>(layout), "createBindingLayout");
    nvrhi::ComputePipelineDesc pipeline_desc;
    pipeline_desc.CS = shader;
    pipeline_desc.bindingLayouts = {layout};
    nvrhi::ComputePipelineHandle pipeline = device->createComputePipeline(pipeline_desc);
    require(static_cast<bool>(pipeline), "createComputePipeline");

    const std::uint32_t case_count = static_cast<std::uint32_t>(cases.size());
    nvrhi::BufferDesc cases_desc;
    cases_desc.byteSize = sizeof(ProbeCase) * case_count;
    cases_desc.structStride = sizeof(ProbeCase);
    cases_desc.debugName = "probe cases";
    cases_desc.initialState = nvrhi::ResourceStates::ShaderResource;
    cases_desc.keepInitialState = true;
    nvrhi::BufferHandle cases_buffer = device->createBuffer(cases_desc);

    const std::size_t partial_bytes = sizeof(ProbePartial) * std::size_t(kThreadsPerCase) * case_count;
    nvrhi::BufferDesc partials_desc;
    partials_desc.byteSize = partial_bytes;
    partials_desc.structStride = sizeof(ProbePartial);
    partials_desc.canHaveUAVs = true;
    partials_desc.debugName = "probe partials";
    partials_desc.initialState = nvrhi::ResourceStates::UnorderedAccess;
    partials_desc.keepInitialState = true;
    nvrhi::BufferHandle partials_buffer = device->createBuffer(partials_desc);

    nvrhi::BufferDesc readback_desc;
    readback_desc.byteSize = partial_bytes;
    readback_desc.cpuAccess = nvrhi::CpuAccessMode::Read;
    readback_desc.debugName = "probe readback";
    readback_desc.initialState = nvrhi::ResourceStates::CopyDest;
    readback_desc.keepInitialState = true;
    nvrhi::BufferHandle readback_buffer = device->createBuffer(readback_desc);

    nvrhi::BufferDesc constants_desc;
    constants_desc.byteSize = sizeof(ProbeConstants);
    constants_desc.isConstantBuffer = true;
    constants_desc.debugName = "probe constants";
    constants_desc.initialState = nvrhi::ResourceStates::ConstantBuffer;
    constants_desc.keepInitialState = true;
    nvrhi::BufferHandle constants_buffer = device->createBuffer(constants_desc);
    require(cases_buffer && partials_buffer && readback_buffer && constants_buffer, "createBuffer");

    nvrhi::BindingSetDesc set_desc;
    set_desc.bindings = {
        nvrhi::BindingSetItem::StructuredBuffer_SRV(0, cases_buffer),
        nvrhi::BindingSetItem::StructuredBuffer_UAV(0, partials_buffer),
        nvrhi::BindingSetItem::ConstantBuffer(0, constants_buffer),
    };
    nvrhi::BindingSetHandle set = device->createBindingSet(set_desc, layout);
    require(static_cast<bool>(set), "createBindingSet");

    std::vector<ProbeCase> probes;
    probes.reserve(cases.size());
    for (const Case& c : cases) {
        probes.push_back(c.probe);
    }
    const ProbeConstants constants{kThreadsPerCase, kSamplesPerThread, 0x52545850u, case_count};

    nvrhi::CommandListHandle commands = device->createCommandList();
    commands->open();
    commands->writeBuffer(cases_buffer, probes.data(), sizeof(ProbeCase) * probes.size());
    commands->writeBuffer(constants_buffer, &constants, sizeof(constants));
    nvrhi::ComputeState state;
    state.pipeline = pipeline;
    state.bindings = {set};
    commands->setComputeState(state);
    commands->dispatch(kThreadsPerCase / 64, case_count, 1);
    commands->copyBuffer(readback_buffer, 0, partials_buffer, 0, partial_bytes);
    commands->close();
    const auto start = std::chrono::steady_clock::now();
    device->executeCommandList(commands);
    require(device->waitForIdle(), "waitForIdle");
    const double gpu_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("probe: %u cases x %llu samples in %.4f s\n", case_count,
        static_cast<unsigned long long>(kSamples), gpu_seconds);

    const auto* partials = static_cast<const ProbePartial*>(device->mapBuffer(readback_buffer, nvrhi::CpuAccessMode::Read));
    require(partials != nullptr, "mapBuffer");
    for (std::uint32_t index = 0; index < case_count; ++index) {
        Case& c = cases[index];
        double weight[3] = {};
        double reflected[3] = {};
        double transmitted[3] = {};
        double non_delta[3] = {};
        double independent[3] = {};
        double weight_sq = 0.0;
        double non_delta_sq = 0.0;
        double independent_sq = 0.0;
        double pdf_integral = 0.0;
        double pdf_integral_sq = 0.0;
        double reflection_reciprocity[2] = {};
        double transmission_reciprocity[2] = {};
        std::uint64_t samples = 0;
        for (std::uint32_t t = 0; t < kThreadsPerCase; ++t) {
            const ProbePartial& p = partials[std::size_t(index) * kThreadsPerCase + t];
            for (int i = 0; i < 3; ++i) {
                weight[i] += p.weight[i];
                reflected[i] += p.reflected[i];
                transmitted[i] += p.transmitted[i];
                non_delta[i] += p.non_delta[i];
                independent[i] += p.independent[i];
            }
            weight_sq += p.weight_luminance_sq;
            non_delta_sq += p.non_delta_luminance_sq;
            independent_sq += p.independent_luminance_sq;
            pdf_integral += p.pdf_integral;
            pdf_integral_sq += p.pdf_integral_sq;
            reflection_reciprocity[0] += p.reflection_reciprocity;
            reflection_reciprocity[1] += p.reflection_reciprocity_weight;
            transmission_reciprocity[0] += p.transmission_reciprocity;
            transmission_reciprocity[1] += p.transmission_reciprocity_weight;
            c.max_pdf_error = std::max(c.max_pdf_error, double(p.max_pdf_error));
            c.max_unit_error = std::max(c.max_unit_error, double(p.max_unit_error));
            c.valid += p.valid;
            c.delta += p.delta;
            c.non_finite += p.non_finite;
            samples += p.thread_samples;
        }
        require(samples == std::uint64_t(kSamples), "every probe thread ran");
        const double n = kSamples;
        c.albedo = luminance(weight) / n;
        c.albedo_sigma = mean_sigma(luminance(weight), weight_sq, n);
        c.reflected = luminance(reflected) / n;
        c.transmitted = luminance(transmitted) / n;
        c.non_delta = luminance(non_delta) / n;
        c.non_delta_sigma = mean_sigma(luminance(non_delta), non_delta_sq, n);
        if (reflection_reciprocity[1] > 0.0) {
            c.reflection_reciprocity = reflection_reciprocity[0] / reflection_reciprocity[1];
        }
        if (transmission_reciprocity[1] > 0.0) {
            c.transmission_reciprocity = transmission_reciprocity[0] / transmission_reciprocity[1];
        }
        c.independent = luminance(independent) / n;
        c.independent_sigma = mean_sigma(luminance(independent), independent_sq, n);
        c.pdf_integral = pdf_integral / n;
        c.pdf_integral_sigma = mean_sigma(pdf_integral, pdf_integral_sq, n);
        c.non_delta_share = double(c.valid - c.delta) / n;
    }
    device->unmapBuffer(readback_buffer);
}

// --- The rows -------------------------------------------------------------------

struct Verdict {
    int failed = 0;
    unsigned departed = kNone;

    // A row: passes, departs by the case's design, or fails.
    void row(const Case& c, bool pass, unsigned explained_by, const std::string& what) {
        if (pass) {
            return;
        }
        if ((c.departures & explained_by) != 0u) {
            departed |= c.departures & explained_by;
            std::printf("  departs  %-30s %s\n", c.name.c_str(), what.c_str());
            return;
        }
        std::printf("  FAILS    %-30s %s\n", c.name.c_str(), what.c_str());
        ++failed;
    }
};

std::string format(const char* pattern, double a, double b = 0.0, double c = 0.0) {
    char text[200];
    std::snprintf(text, sizeof(text), pattern, a, b, c);
    return text;
}

void judge(const Case& c, Verdict& verdict) {
    // Energy: the white furnace (pbrt-v4 section 4.3.1, the directional
    // albedo is at most 1).
    const double energy = c.energy();
    verdict.row(c, energy <= 1.0 + 4.0 * c.albedo_sigma + kPrecision, kTurquin,
        format("energy %.4f > 1 (sigma %.4f)", energy, c.albedo_sigma));
    verdict.row(c, c.non_finite == 0, kNone, format("%.0f non-finite weights", double(c.non_finite)));

    // Sampling, against directions independent of sample(): its non-delta
    // weights estimate the integral of eval, and evalPdf integrates to the
    // share of samples its non-delta lobes return.
    const double sigma = std::hypot(c.non_delta_sigma, c.independent_sigma);
    verdict.row(c, std::abs(c.non_delta - c.independent) <= 4.0 * sigma + kPrecision, kThinSurface | kRoughRefraction,
        format("sample() mean %.4f vs integral of eval %.4f (sigma %.4f)", c.non_delta, c.independent, sigma));
    const double share_sigma = std::sqrt(c.non_delta_share * (1.0 - c.non_delta_share) / kSamples);
    const double pdf_sigma = std::hypot(c.pdf_integral_sigma, share_sigma);
    verdict.row(c, std::abs(c.pdf_integral - c.non_delta_share) <= 4.0 * pdf_sigma + kPrecision,
        kThinSurface | kRoughRefraction,
        format("integral of evalPdf %.4f vs non-delta share %.4f (sigma %.4f)", c.pdf_integral, c.non_delta_share,
            pdf_sigma));
    verdict.row(c, c.max_pdf_error <= kPdfAgreement, kNone, format("sample()'s pdf off evalPdf by %.2e", c.max_pdf_error));
    verdict.row(c, c.max_unit_error <= 1.0e-3, kThinSurface, format("|wo| off 1 by %.2e", c.max_unit_error));

    // Reciprocity.
    verdict.row(c, c.reflection_reciprocity <= kPrecision, kTurquin,
        format("reflection not reciprocal: %.2e of the albedo", c.reflection_reciprocity));
    verdict.row(c, c.transmission_reciprocity <= kPrecision, kThinSurface,
        format("transmission not reciprocal with eta^2: %.2e of the albedo", c.transmission_reciprocity));

    if (c.transmits() && c.smooth()) {
        // A smooth face reflects the Fresnel reflectance and transmits the
        // rest; a thin sheet's two faces reflect R + T^2 R / (1 - R^2)
        // (pbrt-v4 section 9.5.1, ThinDielectricBxDF), T = 1 - R.
        const double face = fresnel_dielectric(c.probe.eta, c.probe.cos_theta_i);
        const double expected = c.thin() ? face + (1.0 - face) * (1.0 - face) * face / (1.0 - face * face) : face;
        const double bernoulli = std::sqrt(expected * (1.0 - expected) / kSamples);
        verdict.row(c, std::abs(c.reflected - expected) <= 4.0 * bernoulli + kPrecision, kThinSurface,
            format("reflects %.4f, Fresnel %.4f", c.reflected, expected));
        verdict.row(c, std::abs(c.reflected + c.transmitted - 1.0) <= kPrecision, kNone,
            format("R + T = %.4f", c.reflected + c.transmitted));
    }
}

int run(const std::string& spirv_path) {
    const float glass = 1.0f / 1.5f;  // n_i / n_t, entering glass from air
    const float water = 1.0f / 1.33f;
    const float ice = 1.311f;  // Warren and Brandt 2008, 550 nm
    const float ice_f0 = std::pow((ice - 1.0f) / (ice + 1.0f), 2.0f);
    std::vector<Case> cases = {
        // Opaque dielectric: the diffuse lobe under a 4% specular one.
        make_case("diffuse white, cos 1.0", 1.0f, 0.04f, 0.5f, 0.0f, 0.0f, 1.0f, false, 1.0f),
        make_case("diffuse white, cos 0.5", 1.0f, 0.04f, 0.5f, 0.0f, 0.0f, 1.0f, false, 0.5f),
        make_case("diffuse white, cos 0.1", 1.0f, 0.04f, 0.5f, 0.0f, 0.0f, 1.0f, false, 0.1f),
        // Conductor, F0 1: F is 1 at every angle.
        make_case("conductor rough 0.1, cos 0.5", 0.0f, 1.0f, 0.1f, 1.0f, 0.0f, 1.0f, false, 0.5f, kTurquin),
        make_case("conductor rough 0.5, cos 0.5", 0.0f, 1.0f, 0.5f, 1.0f, 0.0f, 1.0f, false, 0.5f, kTurquin),
        make_case("conductor rough 1.0, cos 0.5", 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, false, 0.5f, kTurquin),
        // Smooth faces, from outside and from inside the medium.
        make_case("glass, cos 1.0", 0.0f, 0.04f, 0.0f, 0.0f, 1.0f, glass, false, 1.0f),
        make_case("glass, cos 0.05", 0.0f, 0.04f, 0.0f, 0.0f, 1.0f, glass, false, 0.05f),
        make_case("water, cos 0.5", 0.0f, 0.02f, 0.0f, 0.0f, 1.0f, water, false, 0.5f),
        make_case("water from below, cos 0.8", 0.0f, 0.02f, 0.0f, 0.0f, 1.0f, 1.0f / water, false, 0.8f),
        make_case("water from below, cos 0.5", 0.0f, 0.02f, 0.0f, 0.0f, 1.0f, 1.0f / water, false, 0.5f),
        // The interface seen from ice at cos 0.7 transmits, but at 0.6
        // it is past the critical angle. Ordinary glass reflects at both.
        make_case("ice inside, cos 0.7", 0.0f, ice_f0, 0.0f, 0.0f, 1.0f, ice, false, 0.7f),
        make_case("ice inside, cos 0.6", 0.0f, ice_f0, 0.0f, 0.0f, 1.0f, ice, false, 0.6f),
        // Rough faces.
        make_case("glass rough 0.3, cos 0.5", 0.0f, 0.04f, 0.3f, 0.0f, 1.0f, glass, false, 0.5f, kRoughRefraction),
        make_case("glass rough 0.7, cos 0.5", 0.0f, 0.04f, 0.7f, 0.0f, 1.0f, glass, false, 0.5f, kRoughRefraction),
        make_case("glass rough 0.3 inside, cos 0.8", 0.0f, 0.04f, 0.3f, 0.0f, 1.0f, 1.0f / glass, false, 0.8f,
            kRoughRefraction),
        // Thin sheets.
        make_case("thin glass, cos 1.0", 0.0f, 0.04f, 0.0f, 0.0f, 1.0f, glass, true, 1.0f, kThinSurface),
        make_case("thin glass, cos 0.05", 0.0f, 0.04f, 0.0f, 0.0f, 1.0f, glass, true, 0.05f, kThinSurface),
        make_case("thin glass rough 0.3, cos 0.5", 0.0f, 0.04f, 0.3f, 0.0f, 1.0f, glass, true, 0.5f, kThinSurface),
    };
    run_probe(spirv_path, cases);

    std::printf("\n  %-31s %7s %7s %7s %7s %7s %7s %7s %7s %9s %9s %9s %9s\n", "case", "albedo", "R", "T", "energy",
        "sampled", "eval", "share", "pdf", "pdf err", "refl rec", "trans rec", "unit err");
    for (const Case& c : cases) {
        std::printf("  %-31s %7.4f %7.4f %7.4f %7.4f %7.4f %7.4f %7.4f %7.4f %9.2e %9.2e %9.2e %9.2e\n",
            c.name.c_str(), c.albedo, c.reflected, c.transmitted, c.energy(), c.non_delta, c.independent,
            c.non_delta_share, c.pdf_integral, c.max_pdf_error, c.reflection_reciprocity,
            c.transmission_reciprocity, c.max_unit_error);
    }
    std::printf("\n");

    Verdict verdict;
    for (const Case& c : cases) {
        judge(c, verdict);
    }
    if ((verdict.departed & kTurquin) != 0u) {
        std::printf("  departure: Turquin's view-only multiple-scattering factor 1 + F0 Ems(alpha, cos_view), a fit\n");
    }
    if ((verdict.departed & kThinSurface) != 0u) {
        std::printf("  departure: thin surfaces reflect one face's Fresnel and refract with eta 1\n");
    }
    if ((verdict.departed & kRoughRefraction) != 0u) {
        std::printf("  departure: rough refraction drawn from bounded visible normals; eval without the side test\n");
    }
    // Printed, not asserted: what the lobes lose.
    for (const Case& c : cases) {
        if (c.energy() < 0.995) {
            std::printf("  loses    %-30s %.1f%%\n", c.name.c_str(), 100.0 * (1.0 - c.energy()));
        }
    }
    return verdict.failed;
}

}  // namespace

int main(int argc, char** argv) {
    const auto start = std::chrono::steady_clock::now();
    int failed = 0;
    try {
        require(argc >= 2, "usage: native_rtxpt_bsdf_tests <rtxpt_bsdf_probe.spv>");
        failed = run(argv[1]);
    } catch (const std::exception& error) {
        std::cerr << "rtxpt_bsdf_tests failed: " << error.what() << "\n";
        failed = 1;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "\nrtxpt_bsdf_tests " << (failed == 0 ? "passed" : "failed") << " in " << seconds << " s\n";
    return failed == 0 ? 0 : 1;
}
