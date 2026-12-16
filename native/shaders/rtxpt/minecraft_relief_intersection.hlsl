// Intersection shaders for Ultra's relief surface (rtxpt/relief_surface.h,
// minecraft_relief_trace.hlsli), compiled as a library of their own so that
// RayTCurrent() (SPIR-V RayTmaxKHR, volatile in an intersection shader alone)
// validates cleanly without sharing the variable with non-intersection stages.

#include "PathTracer/Config.h"
#include "minecraft_bindings.hlsli"

// Closest-hit intersection for path and water-surface rays: reports the
// nearest hit within [RayTMin(), RayTCurrent()] with its surface direction
// and plane packed into BuiltInTriangleIntersectionAttributes. A ray past the
// camera's carries its path's cone in its tMin (ReliefConeTMin), which picks
// the level its march reads.
[shader("intersection")]
void ReliefIntersection()
{
    SectionHitEntry row;
    ReliefHit hit;
    ReliefView view = MinecraftReliefView();
    float tMin = RayTMin();
    ReliefConeFromTMin(view, tMin);
    if (!LoadSectionRow(t_SectionTable, int(InstanceID()), row) || !DisplacedRow(row)
        || !ReliefIntersect(row, PrimitiveIndex(), ObjectRayOrigin(), ObjectRayDirection(), tMin, RayTCurrent(), view,
            hit))
        return;
    BuiltInTriangleIntersectionAttributes attributes;
    attributes.barycentrics = float2(asfloat(ReliefHitWord(hit)), hit.plane);
    ReportHit(hit.t, kReliefHitKind, attributes);
}

// First-hit visibility intersection for shadow/air-visibility rays
// (ACCEPT_FIRST_HIT_AND_END_SEARCH): stops as soon as any solid crossing is
// proven within [RayTMin(), RayTCurrent()].
[shader("intersection")]
void ReliefVisibilityIntersection()
{
    SectionHitEntry row;
    float hitT;
    ReliefView view = MinecraftReliefView();
    float tMin = RayTMin();
    ReliefConeFromTMin(view, tMin);
    if (!LoadSectionRow(t_SectionTable, int(InstanceID()), row) || !DisplacedRow(row)
        || !ReliefVisibilityIntersect(row, PrimitiveIndex(), ObjectRayOrigin(), ObjectRayDirection(), tMin,
            RayTCurrent(), view, hitT))
        return;
    BuiltInTriangleIntersectionAttributes attributes;
    attributes.barycentrics = float2(0.0, 0.0);
    ReportHit(hitT, kReliefHitKind, attributes);
}
