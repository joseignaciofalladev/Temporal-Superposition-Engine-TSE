// Implementation of Temporal Superposition Engine (TSE)

#include "TemporalSuperpositionEngine.h"

namespace tx {

TemporalSuperpositionEngine::TemporalSuperpositionEngine(int w, int h, Params p)
    : width_(w), height_(h), params_(p), frameIndex_(0)
{
    size_t n = size_t(width_) * size_t(height_);
    shortAcc_.assign(n, PixelF(0,0,0,1));
    midAcc_.assign(n, PixelF(0,0,0,1));
    longAcc_.assign(n, PixelF(0,0,0,1));
    output_.assign(n, PixelF(0,0,0,1));
    prevDepth_.assign(n, 1e9f);
    prevMotion_.assign(n, Vec2(0.f,0.f));
    reprojShort_.assign(n, PixelF());
    reprojMid_.assign(n, PixelF());
    reprojLong_.assign(n, PixelF());
    confidenceMask_.assign(n, 0.0f);
}

TemporalSuperpositionEngine::~TemporalSuperpositionEngine() = default;

void TemporalSuperpositionEngine::ResetFull() {
    size_t n = size_t(width_) * size_t(height_);
    std::fill(shortAcc_.begin(), shortAcc_.end(), PixelF(0,0,0,1));
    std::fill(midAcc_.begin(), midAcc_.end(), PixelF(0,0,0,1));
    std::fill(longAcc_.begin(), longAcc_.end(), PixelF(0,0,0,1));
    std::fill(output_.begin(), output_.end(), PixelF(0,0,0,1));
    std::fill(prevDepth_.begin(), prevDepth_.end(), 1e9f);
    std::fill(prevMotion_.begin(), prevMotion_.end(), Vec2(0,0));
    std::fill(reprojShort_.begin(), reprojShort_.end(), PixelF());
    std::fill(reprojMid_.begin(), reprojMid_.end(), PixelF());
    std::fill(reprojLong_.begin(), reprojLong_.end(), PixelF());
    std::fill(confidenceMask_.begin(), confidenceMask_.end(), 0.0f);
    frameIndex_ = 0;
}

void TemporalSuperpositionEngine::ResetLongTerm() {
    std::fill(longAcc_.begin(), longAcc_.end(), PixelF(0,0,0,1));
}

PixelF TemporalSuperpositionEngine::BilinearSampleRGBA(const ImageRGBA& img, float fx, float fy) const {
    if (fx < 0.0f || fy < 0.0f || fx >= float(width_) || fy >= float(height_)) return PixelF(0,0,0,1);
    int x0 = int(std::floor(fx));
    int y0 = int(std::floor(fy));
    int x1 = std::min(x0+1, width_-1);
    int y1 = std::min(y0+1, height_-1);
    float sx = fx - float(x0);
    float sy = fy - float(y0);
    const PixelF &p00 = img[idx(x0,y0)];
    const PixelF &p10 = img[idx(x1,y0)];
    const PixelF &p01 = img[idx(x0,y1)];
    const PixelF &p11 = img[idx(x1,y1)];
    PixelF a = p00*(1.0f-sx) + p10*(sx);
    PixelF b = p01*(1.0f-sx) + p11*(sx);
    return a*(1.0f-sy) + b*(sy);
}

float TemporalSuperpositionEngine::BilinearSampleDepth(const ImageDepth& img, float fx, float fy) const {
    if (fx < 0.0f || fy < 0.0f || fx >= float(width_) || fy >= float(height_)) return 1e9f;
    int x0 = int(std::floor(fx));
    int y0 = int(std::floor(fy));
    int x1 = std::min(x0+1, width_-1);
    int y1 = std::min(y0+1, height_-1);
    float sx = fx - float(x0);
    float sy = fy - float(y0);
    float d00 = img[idx(x0,y0)];
    float d10 = img[idx(x1,y0)];
    float d01 = img[idx(x0,y1)];
    float d11 = img[idx(x1,y1)];
    float a = d00*(1.0f-sx) + d10*sx;
    float b = d01*(1.0f-sx) + d11*sx;
    return a*(1.0f-sy) + b*sy;
}

Vec2 TemporalSuperpositionEngine::BilinearSampleMotion(const ImageMotion& img, float fx, float fy) const {
    if (fx < 0.0f || fy < 0.0f || fx >= float(width_) || fy >= float(height_)) return Vec2(0,0);
    int x0 = int(std::floor(fx));
    int y0 = int(std::floor(fy));
    int x1 = std::min(x0+1, width_-1);
    int y1 = std::min(y0+1, height_-1);
    float sx = fx - float(x0);
    float sy = fy - float(y0);
    const Vec2 &m00 = img[idx(x0,y0)];
    const Vec2 &m10 = img[idx(x1,y0)];
    const Vec2 &m01 = img[idx(x0,y1)];
    const Vec2 &m11 = img[idx(x1,y1)];
    Vec2 a((1.0f-sx)*m00.x + sx*m10.x, (1.0f-sx)*m00.y + sx*m10.y);
    Vec2 b((1.0f-sx)*m01.x + sx*m11.x, (1.0f-sx)*m01.y + sx*m11.y);
    return Vec2(a.x*(1.0f-sy) + b.x*sy, a.y*(1.0f-sy) + b.y*sy);
}

// Reprojects srcAcc into outReproj using previous depth+motion (prevMotion maps prev->cur in pixels)
void TemporalSuperpositionEngine::ReprojectAccum(const ImageRGBA& srcAcc, const ImageDepth& srcDepth, const ImageMotion& srcMotion, ImageRGBA& outReproj)
{
    // We will map previous-frame pixels into current-frame coordinates using previous motion vectors.
    // For pixel p at (x,y) in previous frame, its motion m = srcMotion[p] is in pixels (dx,dy)
    // So prev pixel projects to (x + m.x, y + m.y) in current frame.
    // We'll splat previous pixel into that location (forward warp) but to keep things simple
    // we will use a reverse-warp strategy: for each current pixel, sample prev coordinate (cur - motion_reprojected)
    // We need prevMotion (motion from prev frame). But since we have stored prevMotion_, we use it as the motion
    // from prev->cur. This function assumes srcMotion is prevMotion_ (previous frame).
    // For safety in CPU implementation we'll reverse-warp:
    size_t n = size_t(width_)*size_t(height_);
    // Initialize outReproj to transparent / zero
    std::fill(outReproj.begin(), outReproj.end(), PixelF(0,0,0,1));

    for (int y=0; y<height_; ++y) {
        for (int x=0; x<width_; ++x) {
            int i = idx(x,y);
            // current pixel coordinates in continuous space
            float cx = float(x);
            float cy = float(y);
            // Sample prev motion at current position (approx): previous pixel that mapped here is at (cx - m.x, cy - m.y)
            Vec2 m = BilinearSampleMotion(srcMotion, cx, cy);
            float prev_x = cx - m.x;
            float prev_y = cy - m.y;
            // Sample previous accumulated color and write to reproj
            PixelF pv = BilinearSampleRGBA(srcAcc, prev_x, prev_y);
            outReproj[i] = pv;
        }
    }
}

// Compute per-pixel confidence by comparing reprojected depth vs current depth and motion magnitude
void TemporalSuperpositionEngine::ComputeConfidence(const ImageDepth& curDepth, const ImageDepth& srcDepth, const ImageMotion& srcMotion)
{
    // For each pixel, sample srcDepth at the reproject location and compare
    for (int y=0; y<height_; ++y) {
        for (int x=0; x<width_; ++x) {
            int i = idx(x,y);
            float cx = float(x), cy = float(y);
            Vec2 m = BilinearSampleMotion(srcMotion, cx, cy);
            float prev_x = cx - m.x;
            float prev_y = cy - m.y;
            float sampledDepth = BilinearSampleDepth(srcDepth, prev_x, prev_y);
            float curD = curDepth[i];
            float depthDiff = std::fabs(sampledDepth - curD);
            // Normalize depthDiff relative to depth magnitude to avoid tiny absolute diffs at near plane
            float denom = std::max(1e-5f, std::fabs(curD)+1e-5f);
            float rel = depthDiff / denom;
            // motion magnitude
            float motMag = std::sqrt(m.x*m.x + m.y*m.y);
            // Confidence: decrease with mismatch and with big motion
            float c = 1.0f - std::min(1.0f, rel / params_.depth_threshold);
            // Additionally penalize large motion
            float motFactor = std::clamp(1.0f - (motMag / params_.motion_clip), 0.0f, 1.0f);
            c *= motFactor;
            // Clamp and bias
            c = std::clamp(c, 0.0f, 1.0f);
            // Apply min/max thresholds
            if (c < params_.min_confidence) c = 0.0f;
            if (c > params_.max_confidence) c = params_.max_confidence;
            confidenceMask_[i] = c;
        }
    }
}

void TemporalSuperpositionEngine::BlendCurrentIntoShort(const ImageRGBA& cur)
{
    // Short-term accumulation: fast decay, trust current frame strongly
    float alpha_prev = params_.short_decay;
    float alpha_cur = 1.0f - alpha_prev;

    size_t n = size_t(width_)*size_t(height_);
    for (size_t i=0;i<n;++i) {
        // simple exponential blend: shortAcc = shortAcc * decay + cur * (1-decay)
        PixelF prev = shortAcc_[i];
        PixelF curp = cur[i];
        shortAcc_[i].r = prev.r * alpha_prev + curp.r * alpha_cur;
        shortAcc_[i].g = prev.g * alpha_prev + curp.g * alpha_cur;
        shortAcc_[i].b = prev.b * alpha_prev + curp.b * alpha_cur;
        shortAcc_[i].a = 1.0f;
    }
}

void TemporalSuperpositionEngine::SuperposeBuffers()
{
    // After reprojection and confidence computed, blend short/mid/long
    // Adaptive weights:
    // w_short = confidence * (1)
    // w_mid = confidence * (1 - motionFactor) * 0.6
    // w_long = confidence * (1 - motionFactor)^2 * 0.3
    // final = mix(curFrame * (1 - stabilization_strength), composite * stabilization_strength)

    size_t n = size_t(width_)*size_t(height_);
    for (size_t i=0;i<n;++i) {
        float c = confidenceMask_[i]; // 0..1
        // motionFactor approximate from confidence (less confidence -> more motion)
        float motionFactor = 1.0f - c;
        // base weights
        float w_short = c * 1.0f;
        float w_mid   = c * (1.0f - motionFactor) * 0.65f;
        float w_long  = c * (1.0f - motionFactor) * (1.0f - motionFactor) * 0.35f;
        // Normalize weights with at least a small epsilon to avoid 0/0
        float sumW = w_short + w_mid + w_long + 1e-6f;
        w_short /= sumW; w_mid/=sumW; w_long/=sumW;

        PixelF s = reprojShort_[i];
        PixelF m = reprojMid_[i];
        PixelF l = reprojLong_[i];

        // Compose
        PixelF composed;
        composed.r = s.r * w_short + m.r * w_mid + l.r * w_long;
        composed.g = s.g * w_short + m.g * w_mid + l.g * w_long;
        composed.b = s.b * w_short + m.b * w_mid + l.b * w_long;
        composed.a = 1.0f;

        // Now integrate with current shortAcc (contains current blended short-term already)
        // final = lerp(composed, shortAcc, stabilization_strength)
        float sstr = params_.temporal_stabilization_strength;
        PixelF final;
        final.r = composed.r * sstr + shortAcc_[i].r * (1.0f - sstr);
        final.g = composed.g * sstr + shortAcc_[i].g * (1.0f - sstr);
        final.b = composed.b * sstr + shortAcc_[i].b * (1.0f - sstr);
        final.a = 1.0f;

        output_[i] = final;

        // Update mid/long accumulators with their decay (they keep long-term memory)
        midAcc_[i].r = midAcc_[i].r * params_.mid_decay + shortAcc_[i].r * (1.0f - params_.mid_decay);
        midAcc_[i].g = midAcc_[i].g * params_.mid_decay + shortAcc_[i].g * (1.0f - params_.mid_decay);
        midAcc_[i].b = midAcc_[i].b * params_.mid_decay + shortAcc_[i].b * (1.0f - params_.mid_decay);

        longAcc_[i].r = longAcc_[i].r * params_.long_decay + midAcc_[i].r * (1.0f - params_.long_decay);
        longAcc_[i].g = longAcc_[i].g * params_.long_decay + midAcc_[i].g * (1.0f - params_.long_decay);
        longAcc_[i].b = longAcc_[i].b * params_.long_decay + midAcc_[i].b * (1.0f - params_.long_decay);
    }
}

const ImageRGBA& TemporalSuperpositionEngine::ProcessFrame(const ImageRGBA& currentColor, const ImageDepth& depth, const ImageMotion& motion)
{
    // Validate inputs
    size_t n = size_t(width_)*size_t(height_);
    if (currentColor.size() != n || depth.size() != n || motion.size() != n) {
        std::cerr << "TSE::ProcessFrame - invalid input sizes\n";
        return output_;
    }

    // 1) Reproject previous accumulations into current frame
    // Use prevDepth_ and prevMotion_ as the "previous frame" metadata
    ReprojectAccum(shortAcc_, prevDepth_, prevMotion_, reprojShort_);
    ReprojectAccum(midAcc_,   prevDepth_, prevMotion_, reprojMid_);
    ReprojectAccum(longAcc_,  prevDepth_, prevMotion_, reprojLong_);

    // 2) Compute per-pixel confidence using reprojected depth vs current depth and prevMotion_
    ComputeConfidence(depth, prevDepth_, prevMotion_);

    // 3) Blend current rendered frame into short-term accumulator (strong)
    BlendCurrentIntoShort(currentColor);

    // 4) Superpose buffers adaptively to produce final stabilized output
    SuperposeBuffers();

    // 5) Advance histories (store current depth and motion for next frame)
    prevDepth_ = depth;
    prevMotion_ = motion;
    frameIndex_++;

    // Telemetry (average confidence)
    if (telemetry_cb_) {
        float avgC = 0.0f;
        for (float v : confidenceMask_) avgC += v;
        avgC /= float(n);
        telemetry_cb_(frameIndex_, avgC);
    }

    return output_;
}

} // namespace tx

// ---------------------- Example usage ----------------------
#ifdef TSE_EXAMPLE_MAIN
#include <cstdio>
int main() {
    using namespace helion;
    int W = 1280, H = 720;
    TemporalSuperpositionEngine::Params p;
    p.short_decay = 0.6f;
    p.mid_decay = 0.9f;
    p.long_decay = 0.985f;
    TemporalSuperpositionEngine tse(W,H,p);

    size_t n = size_t(W)*size_t(H);
    ImageRGBA cur(n, PixelF(0.1f,0.2f,0.3f,1.0f));
    ImageDepth depth(n, 10.0f); // constant depth
    ImageMotion motion(n, Vec2(0.0f,0.0f));
    tse.SetTelemetryCallback([](uint64_t fi, float avgC){ printf("frame %llu avgConf %f\n", (unsigned long long)fi, avgC); });
    for (int i=0;i<10;i++) {
        const ImageRGBA &out = tse.ProcessFrame(cur, depth, motion);
        // ... output would be used by renderer/compositor
    }
    return 0;
}
#endif