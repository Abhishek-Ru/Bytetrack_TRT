#ifndef BYTETRACK_H
#define BYTETRACK_H

#include "common_types.h"
#include <vector>
#include <deque>

namespace yolo_trt {

// Simple track state for ByteTrack
struct Track {
    int track_id;
    float x1, y1, x2, y2;
    float score;
    int class_id;
    int age;               // Frames since last match
    int hits;              // Total successful matches
    
    Track() : track_id(-1), x1(0), y1(0), x2(0), y2(0), 
              score(0), class_id(-1), age(0), hits(0) {}
};

class ByteTracker {
public:
    explicit ByteTracker(const PipelineConfig& config);
    ~ByteTracker() = default;

    // Update tracks with new detections
    std::vector<TrackedObject> update(const std::vector<Detection>& detections);

private:
    PipelineConfig config_;
    std::vector<Track> tracked_tracks_;
    std::vector<Track> lost_tracks_;
    int next_track_id_;
    int frame_id_;

    // IoU calculation
    float calculateIoU(const Track& track, const Detection& det) const;
    
    // Linear assignment (Hungarian algorithm simplified)
    std::vector<std::pair<int, int>> linearAssignment(
        const std::vector<Track>& tracks,
        const std::vector<Detection>& detections,
        float threshold
    );
    
    // Cost matrix computation
    std::vector<std::vector<float>> computeCostMatrix(
        const std::vector<Track>& tracks,
        const std::vector<Detection>& detections
    ) const;
    
    // Track management
    void removeDeadTracks();
    Track createNewTrack(const Detection& det);
    void updateTrack(Track& track, const Detection& det);
};

} // namespace yolo_trt

#endif // BYTETRACK_H
