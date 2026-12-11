#ifndef LARP_VIEW_HEAP_LAYOUT_INCLUDED
#define LARP_VIEW_HEAP_LAYOUT_INCLUDED

// The build supplies the descriptor count for each installed variant.
// Match descriptor::host::title_end and its reserved single and staged regions.
#ifndef LARP_VIEW_HEAP_SIZE
#define LARP_VIEW_HEAP_SIZE 1000000u
#endif
static const uint NULL_SLOT = LARP_VIEW_HEAP_SIZE - 1u;
static const uint TITLE_LIMIT = NULL_SLOT - 1u - (1u << 17u) - (1u << 18u);
static const uint HEAP_VIEW_SLOT = TITLE_LIMIT + 1u;

#ifdef LARP_NO_RAY_QUERY
// DXR Tier 1.0 fallback: substitui inline RayQuery por um stub de miss limpo.
// Requer HLSL 2021 (-HV 2021, já usado em apps/larp/build.rs).
template<uint Flags>
struct LarpNoRayQuery
{
    float _tmax;

    void TraceRayInline(ByteAddressBuffer accel, uint instance_flags, uint mask, RayDesc ray)
    {
        _tmax = ray.TMax;
    }

    bool Proceed() { return false; }
    void Abort() {}
    void CommitNonOpaqueTriangleHit() {}

    uint CommittedStatus() { return 0u; } // COMMITTED_NOTHING
    float CommittedRayT() { return _tmax; }
    float2 CommittedTriangleBarycentrics() { return float2(0.0f, 0.0f); }
    bool CommittedTriangleFrontFace() { return false; }
    uint CommittedInstanceIndex() { return 0u; }
    uint CommittedInstanceID() { return 0u; }
    uint CommittedInstanceContributionToHitGroupIndex() { return 0u; }
    uint CommittedGeometryIndex() { return 0u; }
    uint CommittedPrimitiveIndex() { return 0u; }
    float3x4 CommittedObjectToWorld3x4()
    {
        return float3x4(
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        );
    }

    uint CandidateType() { return 0u; }
    float CandidateTriangleRayT() { return 0.0f; }
    float2 CandidateTriangleBarycentrics() { return float2(0.0f, 0.0f); }
    bool CandidateTriangleFrontFace() { return false; }
    uint CandidateInstanceIndex() { return 0u; }
    uint CandidateInstanceID() { return 0u; }
    uint CandidateInstanceContributionToHitGroupIndex() { return 0u; }
    uint CandidateGeometryIndex() { return 0u; }
    uint CandidatePrimitiveIndex() { return 0u; }
};

#define RayQuery LarpNoRayQuery
#define RaytracingAccelerationStructure ByteAddressBuffer
#endif

#endif
