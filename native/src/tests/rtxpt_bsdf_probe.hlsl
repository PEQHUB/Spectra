// RTXPT's StandardBSDF lobes (FalcorBSDF, Rtxpt/Shaders/PathTracer/BSDFs/
// BxDF.hlsli), sampled for the offline transport suite (rtxpt_bsdf_tests.cpp)
// as the path tracer samples them: the same compiler and macros, fp32 for
// its low-precision types (native/CMakeLists.txt, RTXPT_MINECRAFT_SPV). Each
// thread draws samplesPerThread directions for one case, from
// the BSDF's sample() and, independently, cosine-weighted, and writes its
// partial sums; the test reduces them.

#include "PathTracer/Config.h"
// The path tracer's own include order: its types (lpfloat, the math helpers)
// before the BSDF.
#include "PathTracer/PathTracerTypes.hlsli"
#include "PathTracer/BSDFs/BxDF.hlsli"

struct ProbeCase
{
    float3 diffuse;
    float roughness;
    float3 specular;
    float metallic;
    float3 transmission;
    float diffuseTransmission;
    float specularTransmission;
    float eta;
    uint thinSurface;
    float cosThetaI;
};

struct ProbePartial
{
    float3 weight;                          // sum of sample()'s weights: the directional albedo's estimator
    float weightLuminanceSq;
    float3 reflected;                       // the part of it that left above the surface
    float nonDeltaLuminanceSq;
    float3 transmitted;                     // and below it
    float independentLuminanceSq;
    float3 nonDelta;                        // the part of it from non-delta lobes
    float maxPdfError;                      // |sample()'s pdf - evalPdf| / the larger, non-delta samples
    float3 independent;                     // sum of eval / p over the cosine-drawn directions
    float maxUnitError;                     // largest | |wo| - 1 | of sample()'s directions
    float pdfIntegral;                      // sum of evalPdf / p over the cosine-drawn directions
    float pdfIntegralSq;
    float reflectionReciprocity;            // sum of |f(wi, wo) - f(wo, wi)| / the larger, weighted by the sample
    float reflectionReciprocityWeight;      // sum of those weights
    float transmissionReciprocity;          // the same for transmission, with its eta^2
    float transmissionReciprocityWeight;
    uint valid;                             // samples sample() returned
    uint delta;                             // of which delta
    uint nonFinite;
    uint threadSamples;
    uint pad0;
    uint pad1;
};

struct ProbeConstants
{
    uint threadsPerCase;
    uint samplesPerThread;
    uint seed;
    uint caseCount;
};

StructuredBuffer<ProbeCase> t_Cases : register(t0);
RWStructuredBuffer<ProbePartial> u_Partials : register(u0);
ConstantBuffer<ProbeConstants> g_Probe : register(b0);

uint PcgHash(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float UniformFloat(inout uint state)
{
    state = PcgHash(state);
    return float(state >> 8) * (1.0 / 16777216.0);
}

float RelativeError(float a, float b)
{
    const float scale = max(a, b);
    return scale > 0.0 ? abs(a - b) / scale : 0.0;
}

[numthreads(64, 1, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID)
{
    const uint caseIndex = dispatchId.y;
    const uint threadIndex = dispatchId.x;
    if (caseIndex >= g_Probe.caseCount || threadIndex >= g_Probe.threadsPerCase)
        return;

    const ProbeCase probe = t_Cases[caseIndex];
    const StandardBSDFData data = StandardBSDFData::make(
        (lpfloat3)probe.diffuse, (lpfloat3)probe.specular, (lpfloat)probe.roughness, (lpfloat)probe.metallic,
        (lpfloat3)probe.transmission, (lpfloat)probe.diffuseTransmission, (lpfloat)probe.specularTransmission);
    ShadingFlags flags = ShadingFlags::make();
    flags.setActiveLobes((uint)LobeType::All);
    flags.setThinSurface(probe.thinSurface != 0);
    const bool transmits = probe.specularTransmission > 0.0 || probe.diffuseTransmission > 0.0;

    const float sinThetaI = sqrt(saturate(1.0 - probe.cosThetaI * probe.cosThetaI));
    const float3 wi = float3(sinThetaI, 0.0, probe.cosThetaI);
    const float3 normal = float3(0.0, 0.0, 1.0);
    FalcorBSDF bsdf = FalcorBSDF::make(flags, normal, wi, data, probe.eta);
    // Generalized reciprocity (Veach 1997, thesis section 5.2; Walter et al.
    // 2007, eq. 21): a radiance BTDF from the side of index eta_I into eta_T
    // satisfies f(wi, wo) / eta_I^2 = f(wo, wi) / eta_T^2, so the forward
    // value is eta^2 = (eta_I / eta_T)^2 times the value seen from the other
    // side, where eta inverts. A thin surface refracts with eta 1.
    const float transmissionScale = probe.thinSurface != 0 ? 1.0 : probe.eta * probe.eta;

    ProbePartial partial = (ProbePartial)0;
    uint rng = PcgHash(g_Probe.seed ^ PcgHash(caseIndex * 0x9E3779B9u ^ PcgHash(threadIndex)));
    for (uint s = 0; s < g_Probe.samplesPerThread; ++s)
    {
        // A direction independent of sample(): cosine-weighted (Malley's
        // method), below the surface half the time when the case transmits.
        {
            const float u1 = UniformFloat(rng);
            const float u2 = UniformFloat(rng);
            const float flip = UniformFloat(rng);
            const float r = sqrt(u1);
            const float phi = 2.0 * K_PI * u2;
            float3 d = float3(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u1, 0.0)));
            float p = d.z * K_1_PI;
            if (transmits)
            {
                p *= 0.5;
                if (flip < 0.5)
                    d.z = -d.z;
            }
            if (p > 0.0)
            {
                const float3 estimate = bsdf.eval(wi, d).rgb / p;
                partial.independent += estimate;
                const float estimateLuminance = Luminance(estimate);
                partial.independentLuminanceSq += estimateLuminance * estimateLuminance;
                const float pdfEstimate = bsdf.evalPdf(wi, d) / p;
                partial.pdfIntegral += pdfEstimate;
                partial.pdfIntegralSq += pdfEstimate * pdfEstimate;
            }
        }

        const float3 u = float3(UniformFloat(rng), UniformFloat(rng), UniformFloat(rng));
        float3 wo;
        float pdf;
        float3 weight;
        uint lobe;
        float lobeP;
        if (!bsdf.sample(wi, wo, pdf, weight, lobe, lobeP, u))
            continue;
        if (any(!isfinite(weight)) || !isfinite(pdf))
        {
            partial.nonFinite++;
            continue;
        }
        partial.valid++;
        partial.weight += weight;
        const float luminance = Luminance(weight);
        partial.weightLuminanceSq += luminance * luminance;
        if (wo.z >= 0.0)
            partial.reflected += weight;
        else
            partial.transmitted += weight;
        partial.maxUnitError = max(partial.maxUnitError, abs(length(wo) - 1.0));

        if ((lobe & (uint)LobeType::Delta) != 0)
        {
            partial.delta++;
            continue;
        }
        partial.nonDelta += weight;
        partial.nonDeltaLuminanceSq += luminance * luminance;
        partial.maxPdfError = max(partial.maxPdfError, RelativeError(pdf, bsdf.evalPdf(wi, wo)));
        // Falcor's eval is the BSDF times |cos| of the outgoing direction.
        const float forward = Luminance(bsdf.eval(wi, wo).rgb) / abs(wo.z);
        if (wo.z > kMinCosTheta)
        {
            FalcorBSDF swapped = FalcorBSDF::make(flags, normal, wo, data, probe.eta);
            const float backward = Luminance(swapped.eval(wo, wi).rgb) / wi.z;
            partial.reflectionReciprocity += luminance * RelativeError(forward, backward);
            partial.reflectionReciprocityWeight += luminance;
        }
        else if (wo.z < -kMinCosTheta)
        {
            // Seen from the other side: the frame turned over, -wo views.
            FalcorBSDF swapped = FalcorBSDF::make(flags, normal, -wo, data, 1.0 / probe.eta);
            const float backward = transmissionScale * Luminance(swapped.eval(-wo, -wi).rgb) / wi.z;
            partial.transmissionReciprocity += luminance * RelativeError(forward, backward);
            partial.transmissionReciprocityWeight += luminance;
        }
    }
    partial.threadSamples = g_Probe.samplesPerThread;
    u_Partials[caseIndex * g_Probe.threadsPerCase + threadIndex] = partial;
}
