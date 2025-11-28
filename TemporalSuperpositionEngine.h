// TemporalSuperpositionEngine.h
// Temporal Superposition Engine (TSE) - header
// Diseño: motor temporal multi-escala para acumulación y estabilización de imágenes.
// Notas: esta implementación es CPU-side, float RGBA linear images. En producción
// conviene portar el núcleo reproyección/mezcla a compute shaders (Vulkan/DX12/PS3 SPU).

#pragma once

#include <vector>
#include <cmath>
#include <cstdint>
#include <functional>
#include <algorithm>
#include <cstring>
#include <iostream>

namespace tx {

// Simple RGBA float pixel (linear)
struct PixelF {
    float r, g, b, a;
    PixelF(): r(0), g(0), b(0), a(1) {}
    PixelF(float _r, float _g, float _b, float _a=1.0f): r(_r), g(_g), b(_b), a(_a) {}
    PixelF& operator+=(PixelF const& o) { r+=o.r; g+=o.g; b+=o.b; a+=o.a; return *this; }
    PixelF operator*(float s) const { return PixelF(r*s, g*s, b*s, a*s); }
};

// Simple 2D vector
struct Vec2 { float x,y; Vec2():x(0),y(0){} Vec2(float X,float Y):x(X),y(Y){} };

// Depth buffer is a single float per pixel (linear depth)
using ImageRGBA = std::vector<PixelF>;
using ImageDepth = std::vector<float>;
using ImageMotion = std::vector<Vec2>; // motion vectors in pixels (dx,dy)

/*
 TemporalSuperpositionEngine
 - width, height
 - maintains three temporal accumulation buffers: short, mid, long
 - each frame:
    1) reproject previous accumulations using motion vectors
    2) compute confidence mask via depth reprojection and motion magnitude
    3) blend current frame into short-term with high weight
    4) superpose short/mid/long using adaptive weights based on motion & variance
    5) output stabilized frame
 - supports hard reset and partial reset
 - hooks: onFrameAccepted (callback) for PASS-Net style telemetry
*/
class TemporalSuperpositionEngine {
public:
    struct Params {
        float short_decay = 0.65f;    // how much previous short-term persists (0..1)
        float mid_decay   = 0.90f;    // mid-term persistence
        float long_decay  = 0.98f;    // long-term persistence
        float motion_clip = 30.0f;    // motion magnitude (pixels) above which temporal reuse is disabled
        float depth_threshold = 0.02f; // relative depth difference threshold for occlusion (units depend on depth)
        float min_confidence = 0.05f;  // minimum blending confidence
        float max_confidence = 0.98f;  // clamp confidence
        float temporal_stabilization_strength = 0.85f; // how strong final stabilization is (0..1)
        bool enable_multi_scale = true;
    };

    TemporalSuperpositionEngine(int w, int h, Params p = Params());
    ~TemporalSuperpositionEngine();

    // Reset everything (full warm start)
    void ResetFull();

    // Reset only long-term memory (e.g., level change)
    void ResetLongTerm();

    // Process a frame: inputs are current rendered color, depth, and motion vectors (screen space pixels)
    // The arrays must be width*height length.
    // Returns a reference to internal output buffer (stabilized RGBA float image).
    const ImageRGBA& ProcessFrame(const ImageRGBA& currentColor, const ImageDepth& depth, const ImageMotion& motion);

    // Get output buffer
    const ImageRGBA& GetOutput() const { return output_; }

    // Optional telemetry callback: receives (frameIndex, averageConfidence)
    void SetTelemetryCallback(std::function<void(uint64_t,float)> cb) { telemetry_cb_ = cb; }

    // Accessors
    int Width() const { return width_; }
    int Height() const { return height_; }
    uint64_t FrameIndex() const { return frameIndex_; }
    Params const& GetParams() const { return params_; }
    void SetParams(const Params& p) { params_ = p; }

private:
    int width_, height_;
    Params params_;
    uint64_t frameIndex_;

    // Accumulation buffers (float RGBA)
    ImageRGBA shortAcc_; // fast-changing details
    ImageRGBA midAcc_;   // mid memory
    ImageRGBA longAcc_;  // slow memory
    ImageRGBA output_;

    // Depth & motion histories for reprojection confidence
    ImageDepth prevDepth_;
    ImageMotion prevMotion_;

    // Temporary buffers used during reprojection
    ImageRGBA reprojShort_;
    ImageRGBA reprojMid_;
    ImageRGBA reprojLong_;
    std::vector<float> confidenceMask_; // per-pixel confidence (0..1)

    // Callback
    std::function<void(uint64_t,float)> telemetry_cb_;

    // internal helpers
    inline int idx(int x,int y) const { return y*width_ + x; }
    PixelF BilinearSampleRGBA(const ImageRGBA& img, float fx, float fy) const;
    float BilinearSampleDepth(const ImageDepth& img, float fx, float fy) const;
    Vec2 BilinearSampleMotion(const ImageMotion& img, float fx, float fy) const;

    void ReprojectAccum(const ImageRGBA& srcAcc, const ImageDepth& srcDepth, const ImageMotion& srcMotion, ImageRGBA& outReproj);
    void ComputeConfidence(const ImageDepth& curDepth, const ImageDepth& srcDepth, const ImageMotion& srcMotion);
    void BlendCurrentIntoShort(const ImageRGBA& cur);
    void SuperposeBuffers();
};

} // namespace tx