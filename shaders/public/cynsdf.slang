// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT
//
// Public inline Slang module for CyNSDF (Cy Neural Signed Distance Field) on CyNNL 0.4.0.
//
// Usage in any compute / fragment / ray-tracing shader:
//   import cynsdf; // compile with -DCYNSDF_COOPVEC=1 -capability spvCooperativeVectorNV for CoopVec
//
// Exposes:
//   - cynsdfEvalDistance     : hybrid CoarseGrid3D early-out + CyNNL neural SDF evaluation
//   - cynsdfEvalNormalTetra  : unbiased 4-point regular tetrahedral normal (single-call-site loop)
//   - cynsdfRaycast          : first point where a ray enters the solid, with its normal
//   - cynsdfTraceSoftShadow  : cone-traced soft shadows (8-16 steps, zero RT cores)
//   - cynsdfEvalAo           : long-range SDF ambient occlusion (4-6 steps)
//   - cynsdfSmin / cynsdfSmax / cynsdfOpSubtract / cynsdfOpIntersect : smooth CSG operators
//   - cynsdfEvalCsgDistance / cynsdfEvalCsgNormalTetra : multi-instance rigid-transformed CSG (BDA)

module cynsdf;

__exported import cynnl;
#if defined(CYNSDF_COOPVEC)
__exported import cynnl_inline_eval_coopvec;
#endif

// ---------------------------------------------------------------------------
// Scalar-layout GPU descriptors (mirror include/cynsdf/vk/sdf_gpu_types.hpp)
// ---------------------------------------------------------------------------
public struct CynsdfDomainDesc {
    public float boundsMinX;
    public float boundsMinY;
    public float boundsMinZ;
    public float domainScale;
    public float boundsMaxX;
    public float boundsMaxY;
    public float boundsMaxZ;
    public float invDomainScale;
    public float domainOriginX;
    public float domainOriginY;
    public float domainOriginZ;
    public float narrowBandNorm;
    public uint coarseResX;
    public uint coarseResY;
    public uint coarseResZ;
    public uint hasCoarseGrid;
    public float eikonalStepNorm;
    public float coarseSafeMarginWorld;
    public uint pad0;
    public uint pad1;
    public uint64_t coarseGridAddr;
};

public struct CynsdfAssetGpuDesc {
    public CynsdfDomainDesc domain;
    public CynnlInlineEvalDesc nnDesc;
    public CynnlInlineAddresses nnAddr;
};

public struct CynsdfParticle {
    public float posX;
    public float posY;
    public float posZ;
    public float radius;
    public float velX;
    public float velY;
    public float velZ;
    public float restitution;
    public float friction;
    public uint pad0;
    public uint pad1;
    public uint pad2;
};

public struct CynsdfCollisionResult {
    public float signedDistance;
    public float normalX;
    public float normalY;
    public float normalZ;
    public uint penetrated;
    public uint usedNeural;
    public uint pad0;
    public uint pad1;
};

public struct CynsdfRay {
    public float originX;
    public float originY;
    public float originZ;
    public float maxDistance;
    public float directionX; // any length
    public float directionY;
    public float directionZ;
    public uint pad0;
};

public struct CynsdfRayHit {
    public float positionX;
    public float positionY;
    public float positionZ;
    public float distance; // the ray's maxDistance on a miss
    public float normalX;
    public float normalY;
    public float normalZ;
    public uint hit;
};

public struct CynsdfRaycastParams {
    public uint maxSteps;
    public uint useCoarseEarlyOut;
};

public struct CynsdfShadowAoParams {
    public float lightDirX;
    public float lightDirY;
    public float lightDirZ;
    public float shadowPenumbraK;
    public float shadowMinT;
    public float shadowMaxT;
    public uint shadowSteps;
    public float aoStepSize;
    public uint aoSteps;
    public float aoIntensity;
    public float normalBias;
    public uint useCoarseEarlyOut;
    public uint pixelCount;
    public uint pad0;
    public uint pad1;
    public uint pad2;
};

public struct CynsdfCsgInstance {
    public float4 row0;
    public float4 row1;
    public float4 row2;
    public float uniformScale;
    public uint assetIndex;
    public uint csgOp;
    public float smoothness;
};

public static const uint CYNSDF_CSG_UNION            = 0u;
public static const uint CYNSDF_CSG_SMOOTH_UNION     = 1u;
public static const uint CYNSDF_CSG_SUBTRACT         = 2u;
public static const uint CYNSDF_CSG_SMOOTH_SUBTRACT  = 3u;
public static const uint CYNSDF_CSG_INTERSECT        = 4u;
public static const uint CYNSDF_CSG_SMOOTH_INTERSECT = 5u;

public float3 cynsdfTetraOffset(uint m) {
    if (m == 0u) return float3( 1.0, -1.0, -1.0);
    if (m == 1u) return float3(-1.0, -1.0,  1.0);
    if (m == 2u) return float3(-1.0,  1.0, -1.0);
    return float3( 1.0,  1.0,  1.0);
}

// ---------------------------------------------------------------------------
// Smooth CSG Operators (bit-matched to include/cynsdf/core/csg.hpp)
// ---------------------------------------------------------------------------
public float cynsdfSmin(float a, float b, float k) {
    if (k <= 1e-7) {
        return min(a, b);
    }
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

public float cynsdfSmax(float a, float b, float k) {
    return -cynsdfSmin(-a, -b, k);
}

public float cynsdfOpSubtract(float a, float b, float k) {
    return cynsdfSmax(a, -b, k);
}

public float cynsdfOpIntersect(float a, float b, float k) {
    return cynsdfSmax(a, b, k);
}

public float cynsdfApplyCsgOp(uint op, float accumDist, float instDist, float k) {
    switch (op) {
    case CYNSDF_CSG_UNION:            return min(accumDist, instDist);
    case CYNSDF_CSG_SMOOTH_UNION:     return cynsdfSmin(accumDist, instDist, k);
    case CYNSDF_CSG_SUBTRACT:         return max(accumDist, -instDist);
    case CYNSDF_CSG_SMOOTH_SUBTRACT:  return cynsdfOpSubtract(accumDist, instDist, k);
    case CYNSDF_CSG_INTERSECT:        return max(accumDist, instDist);
    case CYNSDF_CSG_SMOOTH_INTERSECT: return cynsdfOpIntersect(accumDist, instDist, k);
    default:                          return min(accumDist, instDist);
    }
}

// True when an instance at least `lowestInstDist` away leaves the accumulated distance as it is: its
// distance does not have to be evaluated (matches csgOpKeepsAccum in core/csg.hpp).
public bool cynsdfCsgOpKeepsAccum(uint op, float accumDist, float lowestInstDist, float smoothness) {
    float k = max(smoothness, 0.0);
    if (op == CYNSDF_CSG_UNION)           return lowestInstDist >= accumDist;
    if (op == CYNSDF_CSG_SMOOTH_UNION)    return lowestInstDist >= accumDist + k;
    if (op == CYNSDF_CSG_SUBTRACT)        return lowestInstDist >= -accumDist;
    if (op == CYNSDF_CSG_SMOOTH_SUBTRACT) return lowestInstDist >= k - accumDist;
    return false; // intersections: the farthest instance decides
}

// ---------------------------------------------------------------------------
// Domain & CoarseGrid3D FP16 Trilinear Helpers
// ---------------------------------------------------------------------------
public float3 cynsdfBoundsMin(CynsdfDomainDesc dom) {
    return float3(dom.boundsMinX, dom.boundsMinY, dom.boundsMinZ);
}
public float3 cynsdfBoundsMax(CynsdfDomainDesc dom) {
    return float3(dom.boundsMaxX, dom.boundsMaxY, dom.boundsMaxZ);
}
public float3 cynsdfDomainOrigin(CynsdfDomainDesc dom) {
    return float3(dom.domainOriginX, dom.domainOriginY, dom.domainOriginZ);
}

public float cynsdfDistanceOutsideBounds(CynsdfDomainDesc dom, float3 p) {
    float3 bMin = cynsdfBoundsMin(dom);
    float3 bMax = cynsdfBoundsMax(dom);
    float3 q = max(bMin - p, max(p - bMax, float3(0.0, 0.0, 0.0)));
    return length(q);
}

public float cynsdfSampleCoarseGridNorm<TBytes : ICynnlBytes>(
    CynsdfDomainDesc dom, TBytes coarseFp16, float3 uvw)
{
    float3 c = clamp(uvw, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float fx = c.x * float(dom.coarseResX) - 0.5;
    float fy = c.y * float(dom.coarseResY) - 0.5;
    float fz = c.z * float(dom.coarseResZ) - 0.5;

    int x0 = clamp(int(floor(fx)), 0, int(dom.coarseResX) - 1);
    int y0 = clamp(int(floor(fy)), 0, int(dom.coarseResY) - 1);
    int z0 = clamp(int(floor(fz)), 0, int(dom.coarseResZ) - 1);

    int x1 = min(x0 + 1, int(dom.coarseResX) - 1);
    int y1 = min(y0 + 1, int(dom.coarseResY) - 1);
    int z1 = min(z0 + 1, int(dom.coarseResZ) - 1);

    float tx = clamp(fx - float(x0), 0.0, 1.0);
    float ty = clamp(fy - float(y0), 0.0, 1.0);
    float tz = clamp(fz - float(z0), 0.0, 1.0);

    uint rx = dom.coarseResX;
    uint ry = dom.coarseResY;

    float c000 = cynnlLoadHalfAsFloat(coarseFp16, (uint(z0) * ry + uint(y0)) * rx + uint(x0));
    float c100 = cynnlLoadHalfAsFloat(coarseFp16, (uint(z0) * ry + uint(y0)) * rx + uint(x1));
    float c010 = cynnlLoadHalfAsFloat(coarseFp16, (uint(z0) * ry + uint(y1)) * rx + uint(x0));
    float c110 = cynnlLoadHalfAsFloat(coarseFp16, (uint(z0) * ry + uint(y1)) * rx + uint(x1));
    float c001 = cynnlLoadHalfAsFloat(coarseFp16, (uint(z1) * ry + uint(y0)) * rx + uint(x0));
    float c101 = cynnlLoadHalfAsFloat(coarseFp16, (uint(z1) * ry + uint(y0)) * rx + uint(x1));
    float c011 = cynnlLoadHalfAsFloat(coarseFp16, (uint(z1) * ry + uint(y1)) * rx + uint(x0));
    float c111 = cynnlLoadHalfAsFloat(coarseFp16, (uint(z1) * ry + uint(y1)) * rx + uint(x1));

    float c00 = lerp(c000, c100, tx);
    float c10 = lerp(c010, c110, tx);
    float c01 = lerp(c001, c101, tx);
    float c11 = lerp(c011, c111, tx);
    float c0 = lerp(c00, c10, ty);
    float c1 = lerp(c01, c11, ty);
    return lerp(c0, c1, tz);
}

public float cynsdfSampleCoarseGridWorld<TBytes : ICynnlBytes>(
    CynsdfDomainDesc dom, TBytes coarseFp16, float3 pWorld)
{
    float3 bMin = cynsdfBoundsMin(dom);
    float3 bMax = cynsdfBoundsMax(dom);
    float dBox = cynsdfDistanceOutsideBounds(dom, pWorld);
    float3 clamped = clamp(pWorld, bMin, bMax);
    float3 uvw = (clamped - bMin) / (bMax - bMin);
    float dClamped = cynsdfSampleCoarseGridNorm(dom, coarseFp16, uvw) * dom.domainScale;
    if (dBox > 0.0) {
        float posC = max(dClamped, 0.0);
        return sqrt(dBox * dBox + posC * posC);
    }
    return dClamped;
}

// ---------------------------------------------------------------------------
// Core Inline Neural SDF Evaluation (FP16 or CoopVec via CyNNL 0.4.0)
// ---------------------------------------------------------------------------
#if defined(CYNSDF_COOPVEC) && defined(CYNSDF_COOPVEC_SDF_FAST)
// Specialized 1D-SDF CoopVec fast path (outputDim == 1 -> OutN = 16, paddedIn in {16, 32},
// HidN in {16, 32, 64}) built directly on CyNNL's cynnl_coopvec & cynnl_inline_eval_coopvec.
// Produces bit-identical results to cynnlEvalInline with ~25x smaller SPIR-V & instant pipeline creation;
// automatically falls back to cynnlEvalInlineFp16 for custom larger topologies or non-CoopVec devices.
float cynsdfEvalCoopVec1DImpl<int HidN, TCoopLayers : ICynnlArray<CynnlCoopLayerMeta>, TCoopBytes : ICynnlCoopVecBytes>(
    CynnlInlineEvalDesc desc,
    float enc[CYNNL_MAX_HIDDEN],
    TCoopLayers gCoopLayers,
    TCoopBytes gCoopWeights,
    TCoopBytes gCoopBiases)
{
    bool opt = (desc.coopVecOptimalLayout != 0u);
    CynnlActivationParams ap = cynnlInlineActivationParams(desc);
    CynnlCoopLayerMeta l0 = gCoopLayers[0u];
    CoopVec<half, HidN> h;
    if (desc.paddedEncodedDim == 16u) {
        CoopVec<half, 16> x;
        [ForceUnroll] for (int i = 0; i < 16; ++i) x[i] = half(enc[i]);
        h = cynnlCoopVecLayer<16, HidN>(x, l0, 0u, 0u, 0u, opt, gCoopWeights, gCoopBiases, ap);
    } else {
        CoopVec<half, 32> x;
        [ForceUnroll] for (int i = 0; i < 32; ++i) x[i] = half(enc[i]);
        h = cynnlCoopVecLayer<32, HidN>(x, l0, 0u, 0u, 0u, opt, gCoopWeights, gCoopBiases, ap);
    }
    for (uint l = 1u; l + 1u < desc.numLayers; ++l) {
        h = cynnlCoopVecLayer<HidN, HidN>(h, gCoopLayers[l], 0u, 0u, 0u, opt, gCoopWeights, gCoopBiases, ap);
    }
    CoopVec<half, 16> y = cynnlCoopVecLayer<HidN, 16>(
        h, gCoopLayers[desc.numLayers - 1u], 0u, 0u, 0u, opt, gCoopWeights, gCoopBiases, ap);
    return float(y[0]);
}
#endif

public float cynsdfEvalNeuralNorm(CynnlInlineEvalDesc nnDesc, CynnlInlineAddresses net, float3 pNorm) {
    float inVec[CYNNL_MAX_HIDDEN];
    float outVec[CYNNL_MAX_HIDDEN];
    inVec[0] = clamp(pNorm.x, 0.0, 1.0);
    inVec[1] = clamp(pNorm.y, 0.0, 1.0);
    inVec[2] = clamp(pNorm.z, 0.0, 1.0);
#if defined(CYNSDF_COOPVEC) && defined(CYNSDF_COOPVEC_SDF_FAST)
    if (cynnlInlineCoopVecReady(nnDesc) && nnDesc.numLayers >= 2u &&
        (nnDesc.paddedEncodedDim == 16u || nnDesc.paddedEncodedDim == 32u) &&
        (nnDesc.hiddenWidth == 16u || nnDesc.hiddenWidth == 32u || nnDesc.hiddenWidth == 64u))
    {
        float enc[CYNNL_MAX_HIDDEN];
        cynnlInlineEncodeFp16(nnDesc, 0u,
            CynnlArrayAt<CynnlEncodingSliceDesc>(net.encodingSlices),
            CynnlArrayAt<CynnlGridLevelDesc>(net.gridLevels),
            CynnlBytesAt(net.encodingParamsFp16), inVec, enc);
        let cLayers = CynnlArrayAt<CynnlCoopLayerMeta>(net.coopLayers);
        let cWeights = CynnlBytesAt(net.coopWeights);
        let cBiases = CynnlBytesAt(net.coopBiases);
        if (nnDesc.hiddenWidth == 16u) return cynsdfEvalCoopVec1DImpl<16>(nnDesc, enc, cLayers, cWeights, cBiases);
        if (nnDesc.hiddenWidth == 32u) return cynsdfEvalCoopVec1DImpl<32>(nnDesc, enc, cLayers, cWeights, cBiases);
        return cynsdfEvalCoopVec1DImpl<64>(nnDesc, enc, cLayers, cWeights, cBiases);
    }
    cynnlEvalInlineFp16(nnDesc, 0u,
        CynnlArrayAt<CynnlEncodingSliceDesc>(net.encodingSlices),
        CynnlArrayAt<CynnlGridLevelDesc>(net.gridLevels),
        CynnlBytesAt(net.encodingParamsFp16),
        CynnlArrayAt<CynnlLayerDesc>(net.mlpLayers),
        CynnlBytesAt(net.mlpFp16), inVec, outVec);
    return outVec[0];
#else
    cynnlEvalInline(nnDesc, 0u, net, inVec, outVec);
    return outVec[0];
#endif
}

public float cynsdfEvalNeuralNorm(CynnlInlineEvalDesc nnDesc, CynnlInlineBuffers net, float3 pNorm) {
    float inVec[CYNNL_MAX_HIDDEN];
    float outVec[CYNNL_MAX_HIDDEN];
    inVec[0] = clamp(pNorm.x, 0.0, 1.0);
    inVec[1] = clamp(pNorm.y, 0.0, 1.0);
    inVec[2] = clamp(pNorm.z, 0.0, 1.0);
#if defined(CYNSDF_COOPVEC) && defined(CYNSDF_COOPVEC_SDF_FAST)
    if (cynnlInlineCoopVecReady(nnDesc) && nnDesc.numLayers >= 2u &&
        (nnDesc.paddedEncodedDim == 16u || nnDesc.paddedEncodedDim == 32u) &&
        (nnDesc.hiddenWidth == 16u || nnDesc.hiddenWidth == 32u || nnDesc.hiddenWidth == 64u))
    {
        float enc[CYNNL_MAX_HIDDEN];
        cynnlInlineEncodeFp16(nnDesc, 0u, net.encodingSlices, net.gridLevels, net.encodingParamsFp16, inVec, enc);
        if (nnDesc.hiddenWidth == 16u) return cynsdfEvalCoopVec1DImpl<16>(nnDesc, enc, net.coopLayers, net.coopWeights, net.coopBiases);
        if (nnDesc.hiddenWidth == 32u) return cynsdfEvalCoopVec1DImpl<32>(nnDesc, enc, net.coopLayers, net.coopWeights, net.coopBiases);
        return cynsdfEvalCoopVec1DImpl<64>(nnDesc, enc, net.coopLayers, net.coopWeights, net.coopBiases);
    }
    cynnlEvalInlineFp16(nnDesc, 0u, net.encodingSlices, net.gridLevels, net.encodingParamsFp16,
                        net.mlpLayers, net.mlpFp16, inVec, outVec);
    return outVec[0];
#else
    cynnlEvalInline(nnDesc, 0u, net, inVec, outVec);
    return outVec[0];
#endif
}

public float cynsdfEvalDistance<TBytes : ICynnlBytes>(
    CynsdfDomainDesc dom,
    CynnlInlineEvalDesc nnDesc,
    CynnlInlineAddresses net,
    TBytes coarseFp16,
    float3 pWorld,
    bool allowCoarseEarlyOut)
{
    if (allowCoarseEarlyOut && dom.hasCoarseGrid != 0u) {
        float dCoarse = cynsdfSampleCoarseGridWorld(dom, coarseFp16, pWorld);
        float bandWorld = max(dom.narrowBandNorm * dom.domainScale, dom.coarseSafeMarginWorld);
        if (abs(dCoarse) > bandWorld) {
            return dCoarse;
        }
    }
    float3 bMin = cynsdfBoundsMin(dom);
    float3 bMax = cynsdfBoundsMax(dom);
    float dBox = cynsdfDistanceOutsideBounds(dom, pWorld);
    float3 clamped = clamp(pWorld, bMin, bMax);
    float3 pNorm = (clamped - cynsdfDomainOrigin(dom)) * dom.invDomainScale;
    float dClamped = cynsdfEvalNeuralNorm(nnDesc, net, pNorm) * dom.domainScale;
    if (dBox > 0.0) {
        float posC = max(dClamped, 0.0);
        return sqrt(dBox * dBox + posC * posC);
    }
    return dClamped;
}

public float cynsdfEvalDistance<TBytes : ICynnlBytes>(
    CynsdfDomainDesc dom,
    CynnlInlineEvalDesc nnDesc,
    CynnlInlineBuffers net,
    TBytes coarseFp16,
    float3 pWorld,
    bool allowCoarseEarlyOut)
{
    if (allowCoarseEarlyOut && dom.hasCoarseGrid != 0u) {
        float dCoarse = cynsdfSampleCoarseGridWorld(dom, coarseFp16, pWorld);
        float bandWorld = max(dom.narrowBandNorm * dom.domainScale, dom.coarseSafeMarginWorld);
        if (abs(dCoarse) > bandWorld) {
            return dCoarse;
        }
    }
    float3 bMin = cynsdfBoundsMin(dom);
    float3 bMax = cynsdfBoundsMax(dom);
    float dBox = cynsdfDistanceOutsideBounds(dom, pWorld);
    float3 clamped = clamp(pWorld, bMin, bMax);
    float3 pNorm = (clamped - cynsdfDomainOrigin(dom)) * dom.invDomainScale;
    float dClamped = cynsdfEvalNeuralNorm(nnDesc, net, pNorm) * dom.domainScale;
    if (dBox > 0.0) {
        float posC = max(dClamped, 0.0);
        return sqrt(dBox * dBox + posC * posC);
    }
    return dClamped;
}

// 4-point regular tetrahedral normal (single-call-site loop for compact SPIR-V).
public float3 cynsdfEvalNormalTetra(
    CynsdfDomainDesc dom,
    CynnlInlineEvalDesc nnDesc,
    CynnlInlineAddresses net,
    float3 pWorld,
    float stepNorm)
{
    float h = (stepNorm > 0.0) ? stepNorm : dom.eikonalStepNorm;
    float3 clamped = clamp(pWorld, cynsdfBoundsMin(dom), cynsdfBoundsMax(dom));
    float3 pNorm = (clamped - cynsdfDomainOrigin(dom)) * dom.invDomainScale;
    float lo = clamp(h, 1e-6, 0.49);
    float3 c = clamp(pNorm, float3(lo, lo, lo), float3(1.0 - lo, 1.0 - lo, 1.0 - lo));

    float3 g = float3(0.0, 0.0, 0.0);
    for (uint m = 0u; m < 4u; ++m) {
        float3 k = cynsdfTetraOffset(m);
        g += k * cynsdfEvalNeuralNorm(nnDesc, net, c + k * h);
    }
    float len = length(g);
    return (len > 1e-12) ? (g / len) : float3(0.0, 1.0, 0.0);
}

public float3 cynsdfEvalNormalTetra(
    CynsdfDomainDesc dom,
    CynnlInlineEvalDesc nnDesc,
    CynnlInlineBuffers net,
    float3 pWorld,
    float stepNorm)
{
    float h = (stepNorm > 0.0) ? stepNorm : dom.eikonalStepNorm;
    float3 clamped = clamp(pWorld, cynsdfBoundsMin(dom), cynsdfBoundsMax(dom));
    float3 pNorm = (clamped - cynsdfDomainOrigin(dom)) * dom.invDomainScale;
    float lo = clamp(h, 1e-6, 0.49);
    float3 c = clamp(pNorm, float3(lo, lo, lo), float3(1.0 - lo, 1.0 - lo, 1.0 - lo));

    float3 g = float3(0.0, 0.0, 0.0);
    for (uint m = 0u; m < 4u; ++m) {
        float3 k = cynsdfTetraOffset(m);
        g += k * cynsdfEvalNeuralNorm(nnDesc, net, c + k * h);
    }
    float len = length(g);
    return (len > 1e-12) ? (g / len) : float3(0.0, 1.0, 0.0);
}

// ---------------------------------------------------------------------------
// Raycast (matches CpuSdfSession::raycast in core/cpu_session.cpp)
// ---------------------------------------------------------------------------
static const float kCynsdfRayMinStep = 1e-3;   // normalized units
static const float kCynsdfRayPrecision = 1e-5; // normalized units
static const float kCynsdfRayStepRatio = 0.9;  // the network is not exactly 1-Lipschitz
static const uint kCynsdfRayMaxBisections = 12u;

static const uint kCynsdfRayMarching = 0u;
static const uint kCynsdfRayRefining = 1u;
static const uint kCynsdfRayNormal = 2u;
static const uint kCynsdfRayDone = 3u;

struct CynsdfRayMarch {
    float3 start; // where the ray enters the domain, tNear away from its origin
    float3 dir;
    float tNear;
    float tEnd;
    float t;        // next sample, from start
    float tOutside; // last point known to be outside the solid
    float tInside;
    uint phase;
    uint count;     // steps, bisections or normal samples done in this phase
    uint maxSteps;
    bool useCoarse;
    float3 gradient;
    CynsdfRayHit result;
};

float3 cynsdfRayPoint(CynsdfRayMarch m, CynsdfDomainDesc dom, float t) {
    float3 p = clamp(m.start + m.dir * t, cynsdfBoundsMin(dom), cynsdfBoundsMax(dom));
    return (p - cynsdfDomainOrigin(dom)) * dom.invDomainScale;
}

CynsdfRayMarch cynsdfBeginRay(CynsdfDomainDesc dom, CynsdfRay ray, CynsdfRaycastParams params) {
    CynsdfRayMarch m;
    m.result.positionX = 0.0; m.result.positionY = 0.0; m.result.positionZ = 0.0;
    m.result.distance = ray.maxDistance;
    m.result.normalX = 0.0; m.result.normalY = 1.0; m.result.normalZ = 0.0;
    m.result.hit = 0u;

    float3 origin = float3(ray.originX, ray.originY, ray.originZ);
    float3 dir = float3(ray.directionX, ray.directionY, ray.directionZ);
    float dirLength = length(dir);
    bool usable = dirLength > 0.0 && isfinite(dirLength) && isfinite(dot(origin, origin));
    m.dir = usable ? dir / dirLength : float3(0.0, 0.0, 1.0);

    // The surface is inside the domain: keep that part of the ray, measured from where it starts.
    float3 inv = 1.0 / float3(abs(m.dir.x) > 1e-12 ? m.dir.x : 1e-12,
                              abs(m.dir.y) > 1e-12 ? m.dir.y : 1e-12,
                              abs(m.dir.z) > 1e-12 ? m.dir.z : 1e-12);
    float3 t0 = (cynsdfBoundsMin(dom) - origin) * inv;
    float3 t1 = (cynsdfBoundsMax(dom) - origin) * inv;
    float3 lo = min(t0, t1);
    float3 hi = max(t0, t1);
    m.tNear = max(0.0, max(lo.x, max(lo.y, lo.z)));
    float tFar = min(ray.maxDistance, min(hi.x, min(hi.y, hi.z)));

    m.start = origin + m.dir * m.tNear;
    m.tEnd = tFar - m.tNear;
    m.t = 0.0;
    m.tOutside = 0.0;
    m.tInside = 0.0;
    m.phase = (usable && m.tNear <= tFar) ? kCynsdfRayMarching : kCynsdfRayDone;
    m.count = 0u;
    m.maxSteps = max(params.maxSteps, 1u);
    m.useCoarse = params.useCoarseEarlyOut != 0u && dom.hasCoarseGrid != 0u;
    m.gradient = float3(0.0, 0.0, 0.0);
    return m;
}

// Step to t + advance, or end of the march.
void cynsdfRayStep(inout CynsdfRayMarch m, CynsdfDomainDesc dom, float advance) {
    m.tOutside = m.t;
    ++m.count;
    if (m.t >= m.tEnd || m.count >= m.maxSteps) {
        m.phase = kCynsdfRayDone;
        return;
    }
    m.t = min(m.t + max(advance, kCynsdfRayMinStep * dom.domainScale), m.tEnd);
}

// The hit is found: its normal is next.
void cynsdfRayFound(inout CynsdfRayMarch m) {
    float3 p = m.start + m.dir * m.tOutside;
    m.result.positionX = p.x;
    m.result.positionY = p.y;
    m.result.positionZ = p.z;
    m.result.distance = m.tNear + m.tOutside;
    m.result.hit = 1u;
    m.phase = kCynsdfRayNormal;
    m.count = 0u;
}

// Where to evaluate the network next, or false when the ray is finished.
bool cynsdfNextRaySample<TBytes : ICynnlBytes>(
    inout CynsdfRayMarch m, CynsdfDomainDesc dom, TBytes coarseFp16, out float3 pNorm)
{
    // Empty space, crossed with the coarse grid alone
    while (m.phase == kCynsdfRayMarching && m.useCoarse) {
        float dc = cynsdfSampleCoarseGridWorld(dom, coarseFp16, m.start + m.dir * m.t);
        if (dc <= dom.coarseSafeMarginWorld * 1.5) {
            break;
        }
        cynsdfRayStep(m, dom, dc - dom.coarseSafeMarginWorld);
    }
    pNorm = cynsdfRayPoint(m, dom, m.phase == kCynsdfRayNormal ? m.tOutside : m.t);
    if (m.phase == kCynsdfRayNormal) {
        float h = dom.eikonalStepNorm;
        float edge = clamp(h, 1e-6, 0.49);
        pNorm = clamp(pNorm, float3(edge, edge, edge), float3(1.0 - edge, 1.0 - edge, 1.0 - edge)) +
                cynsdfTetraOffset(m.count) * h;
    }
    return m.phase != kCynsdfRayDone;
}

void cynsdfAdvanceRay(inout CynsdfRayMarch m, CynsdfDomainDesc dom, float dNorm) {
    if (m.phase == kCynsdfRayMarching) {
        if (dNorm > 0.0) {
            cynsdfRayStep(m, dom, kCynsdfRayStepRatio * dNorm * dom.domainScale);
            return;
        }
        m.tInside = m.t;
        m.phase = kCynsdfRayRefining;
        m.count = 0u;
    } else if (m.phase == kCynsdfRayRefining) {
        if (dNorm <= 0.0) {
            m.tInside = m.t;
        } else {
            m.tOutside = m.t;
        }
        ++m.count;
    } else {
        m.gradient += cynsdfTetraOffset(m.count) * dNorm;
        ++m.count;
        if (m.count == 4u) {
            float len = length(m.gradient);
            if (len > 1e-12) {
                m.result.normalX = m.gradient.x / len;
                m.result.normalY = m.gradient.y / len;
                m.result.normalZ = m.gradient.z / len;
            }
            m.phase = kCynsdfRayDone;
        }
        return;
    }
    if (m.count >= kCynsdfRayMaxBisections || m.tInside - m.tOutside <= kCynsdfRayPrecision * dom.domainScale) {
        cynsdfRayFound(m);
    } else {
        m.t = 0.5 * (m.tOutside + m.tInside);
    }
}

// First point where a ray enters the solid, with its normal. A ray starting inside hits at distance
// 0. Solids thinner than 1/1000 of the domain can be missed.
public CynsdfRayHit cynsdfRaycast<TBytes : ICynnlBytes>(
    CynsdfDomainDesc dom,
    CynnlInlineEvalDesc nnDesc,
    CynnlInlineBuffers net,
    TBytes coarseFp16,
    CynsdfRay ray,
    CynsdfRaycastParams params)
{
    CynsdfRayMarch march = cynsdfBeginRay(dom, ray, params);
    float3 pNorm;
    // One network call site for the march, the refinement of the hit and its normal.
    while (cynsdfNextRaySample(march, dom, coarseFp16, pNorm)) {
        cynsdfAdvanceRay(march, dom, cynsdfEvalNeuralNorm(nnDesc, net, pNorm));
    }
    return march.result;
}

public CynsdfRayHit cynsdfRaycast<TBytes : ICynnlBytes>(
    CynsdfDomainDesc dom,
    CynnlInlineEvalDesc nnDesc,
    CynnlInlineAddresses net,
    TBytes coarseFp16,
    CynsdfRay ray,
    CynsdfRaycastParams params)
{
    CynsdfRayMarch march = cynsdfBeginRay(dom, ray, params);
    float3 pNorm;
    // One network call site for the march, the refinement of the hit and its normal.
    while (cynsdfNextRaySample(march, dom, coarseFp16, pNorm)) {
        cynsdfAdvanceRay(march, dom, cynsdfEvalNeuralNorm(nnDesc, net, pNorm));
    }
    return march.result;
}

// Fractions of the domain, so that results do not depend on the unit of length
// (match core/cpu_session.cpp).
public static const float kCynsdfShadowHit = 5e-5;     // closer than this, a shadow ray is blocked
public static const float kCynsdfShadowMinStep = 2.5e-3;
public static const float kCynsdfContactGap = 5e-5;    // left between a particle and the surface

// A particle whose centre is inside the solid is moved until it is out, not once. Halfway
// between two faces the normal flips from side to side: after the free steps it never turns back.
public static const uint kCynsdfContactFreeSteps = 3u;
public static const uint kCynsdfContactMaxSteps = 16u;

// Factor of the occlusion summed over the samples, in lengths: 1 for the default aoStepSize.
public float cynsdfAoScale(CynsdfShadowAoParams params) {
    return (params.aoStepSize > 0.0) ? 0.06 / params.aoStepSize : 0.0;
}

// ---------------------------------------------------------------------------
// Cone-Traced Soft Shadows (8-16 steps) & Long-Range SDF AO (single-call-site)
// ---------------------------------------------------------------------------
public float cynsdfTraceSoftShadow<TBytes : ICynnlBytes>(
    CynsdfDomainDesc dom,
    CynnlInlineEvalDesc nnDesc,
    CynnlInlineBuffers net,
    TBytes coarseFp16,
    float3 worldPos,
    float3 surfaceNormal,
    CynsdfShadowAoParams params)
{
    float3 L = normalize(float3(params.lightDirX, params.lightDirY, params.lightDirZ));
    float3 ro = worldPos + normalize(surfaceNormal) * params.normalBias;
    bool useCoarse = (params.useCoarseEarlyOut != 0u) && (dom.hasCoarseGrid != 0u);
    float coarseMargin = dom.coarseSafeMarginWorld;

    float res = 1.0;
    float hitDistance = kCynsdfShadowHit * dom.domainScale;
    float t = max(params.shadowMinT, hitDistance);
    uint steps = max(params.shadowSteps, 1u);

    for (uint s = 0u; s < steps && t < params.shadowMaxT; ++s) {
        float3 p = ro + L * t;
        float d = 0.0;
        bool usedCoarse = false;
        if (useCoarse) {
            d = cynsdfSampleCoarseGridWorld(dom, coarseFp16, p);
            usedCoarse = d > coarseMargin * 1.5;
        }
        if (!usedCoarse) {
            d = cynsdfEvalDistance(dom, nnDesc, net, coarseFp16, p, false);
        }
        if (d < hitDistance) {
            return 0.0;
        }
        res = min(res, clamp(params.shadowPenumbraK * d / t, 0.0, 1.0));
        // Only the step is reduced by the margin of the grid: the penumbra needs the distance itself.
        t += max(usedCoarse ? d - coarseMargin : d, kCynsdfShadowMinStep * dom.domainScale);
    }
    return clamp(res, 0.0, 1.0);
}

public float cynsdfEvalAo<TBytes : ICynnlBytes>(
    CynsdfDomainDesc dom,
    CynnlInlineEvalDesc nnDesc,
    CynnlInlineBuffers net,
    TBytes coarseFp16,
    float3 worldPos,
    float3 surfaceNormal,
    CynsdfShadowAoParams params)
{
    float3 N = normalize(surfaceNormal);
    bool useCoarse = (params.useCoarseEarlyOut != 0u) && (dom.hasCoarseGrid != 0u);
    uint steps = max(params.aoSteps, 1u);

    float occ = 0.0;
    float weight = 1.0;
    for (uint i = 1u; i <= steps; ++i) {
        float h = params.aoStepSize * float(i);
        float3 p = worldPos + N * h;
        float d = cynsdfEvalDistance(dom, nnDesc, net, coarseFp16, p, useCoarse);
        occ += max(h - d, 0.0) * weight;
        weight *= 0.65;
    }
    return clamp(1.0 - params.aoIntensity * cynsdfAoScale(params) * occ, 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// Multi-Instance Smooth CSG over BDA CynsdfAssetGpuDesc[]
// ---------------------------------------------------------------------------
public float3 cynsdfTransformPoint(CynsdfCsgInstance inst, float3 pWorld) {
    float4 p4 = float4(pWorld, 1.0);
    return float3(dot(inst.row0, p4), dot(inst.row1, p4), dot(inst.row2, p4));
}

// Whether assets[index] can be read and used: a descriptor filled with zeros is an asset removed.
bool cynsdfAssetExists<TAssets : ICynnlArray<CynsdfAssetGpuDesc>>(TAssets assets, uint assetCount, uint index) {
    if (index >= assetCount) {
        return false;
    }
    return assets[index].domain.domainScale > 0.0;
}

// Instances of an asset that does not exist are skipped (matches CpuSdfSession::evalCsgDistance).
public float cynsdfEvalCsgDistance<TAssets : ICynnlArray<CynsdfAssetGpuDesc>, TInsts : ICynnlArray<CynsdfCsgInstance>>(
    TAssets assets,
    uint assetCount,
    TInsts instances,
    uint instanceCount,
    float3 pWorld,
    bool allowCoarseEarlyOut)
{
    float accum = 1e6;
    bool initialized = false;
    uint i = 0u;
    while (true) {
        // Go to the next instance that matters: each thread moves at its own pace, so that threads
        // near different instances evaluate the network together.
        while (i < instanceCount) {
            CynsdfCsgInstance next = instances[i];
            if (cynsdfAssetExists(assets, assetCount, next.assetIndex)) {
                if (!initialized) {
                    break;
                }
                // cynsdfEvalDistance() is never below the distance to the box (0.999999: rounding).
                float dBox = cynsdfDistanceOutsideBounds(assets[next.assetIndex].domain, cynsdfTransformPoint(next, pWorld));
                if (dBox <= 0.0 || !cynsdfCsgOpKeepsAccum(next.csgOp, accum, dBox * next.uniformScale * 0.999999, next.smoothness)) {
                    break;
                }
            }
            ++i;
        }
        if (i >= instanceCount) {
            break;
        }
        CynsdfCsgInstance inst = instances[i];
        CynsdfAssetGpuDesc asset = assets[inst.assetIndex];
        float3 pLocal = cynsdfTransformPoint(inst, pWorld);
        CynnlBytesAt coarse = CynnlBytesAt(asset.domain.coarseGridAddr);
        float dLocal = cynsdfEvalDistance(asset.domain, asset.nnDesc, asset.nnAddr, coarse, pLocal, allowCoarseEarlyOut);
        float dWorld = dLocal * inst.uniformScale;
        if (!initialized) {
            accum = dWorld;
            initialized = true;
        } else {
            accum = cynsdfApplyCsgOp(inst.csgOp, accum, dWorld, inst.smoothness);
        }
        ++i;
    }
    return accum;
}

public float3 cynsdfEvalCsgNormalTetra<TAssets : ICynnlArray<CynsdfAssetGpuDesc>, TInsts : ICynnlArray<CynsdfCsgInstance>>(
    TAssets assets,
    uint assetCount,
    TInsts instances,
    uint instanceCount,
    float3 pWorld,
    float stepWorld)
{
    float h = max(stepWorld, 1e-5);
    float3 g = float3(0.0, 0.0, 0.0);
    for (uint m = 0u; m < 4u; ++m) {
        float3 k = cynsdfTetraOffset(m);
        g += k * cynsdfEvalCsgDistance(assets, assetCount, instances, instanceCount, pWorld + k * h, false);
    }
    float len = length(g);
    return (len > 1e-12) ? (g / len) : float3(0.0, 1.0, 0.0);
}
