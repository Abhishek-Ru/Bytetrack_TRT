#include "bytetrack.h"
#include <algorithm>
#include <limits>

namespace yolo_trt {

ByteTracker::ByteTracker(const PipelineConfig& config)
    : config_(config)
    , next_track_id_(1)
    , frame_id_(0) {
    tracked_tracks_.reserve(100);
    lost_tracks_.reserve(100);
}

float ByteTracker::calculateIoU(const Track& track, const Detection& det) const {
    const float xx1 = std::max(track.x1, det.x1);
    const float yy1 = std::max(track.y1, det.y1);
    const float xx2 = std::min(track.x2, det.x2);
    const float yy2 = std::min(track.y2, det.y2);
    
    const float w = std::max(0.0f, xx2 - xx1);
    const float h = std::max(0.0f, yy2 - yy1);
    const float intersection = w * h;
    
    const float track_area = (track.x2 - track.x1) * (track.y2 - track.y1);
    const float det_area = (det.x2 - det.x1) * (det.y2 - det.y1);
    const float union_area = track_area + det_area - intersection;
    
    return (union_area > 0) ? (intersection / union_area) : 0.0f;
}

std::vector<std::vector<float>> ByteTracker::computeCostMatrix(
    const std::vector<Track>& tracks,
    const std::vector<Detection>& detections
) const {
    std::vector<std::vector<float>> cost_matrix(tracks.size(),
        std::vector<float>(detections.size(), 0.0f));
    
    for (size_t i = 0; i < tracks.size(); ++i) {
        for (size_t j = 0; j < detections.size(); ++j) {
            cost_matrix[i][j] = calculateIoU(tracks[i], detections[j]);
        }
    }
    
    return cost_matrix;
}

std::vector<std::pair<int, int>> ByteTracker::linearAssignment(
    const std::vector<Track>& tracks,
    const std::vector<Detection>& detections,
    float threshold
) {
    if (tracks.empty() || detections.empty()) {
        return {};
    }
    
    // Compute cost matrix (IoU scores)
    auto cost_matrix = computeCostMatrix(tracks, detections);
    
    // Greedy assignment (simplified version of Hungarian algorithm)
    // For production, consider using a proper Hungarian algorithm implementation
    std::vector<bool> track_matched(tracks.size(), false);
    std::vector<bool> det_matched(detections.size(), false);
    std::vector<std::pair<int, int>> matches;
    
    // Sort by IoU score (highest first)
    std::vector<std::tuple<float, int, int>> candidates;
    for (size_t i = 0; i < tracks.size(); ++i) {
        for (size_t j = 0; j < detections.size(); ++j) {
            if (cost_matrix[i][j] >= threshold) {
                candidates.emplace_back(cost_matrix[i][j], i, j);
            }
        }
    }
    
    std::sort(candidates.begin(), candidates.end(),
        [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
    
    for (const auto& [iou, track_idx, det_idx] : candidates) {
        if (!track_matched[track_idx] && !det_matched[det_idx]) {
            matches.emplace_back(track_idx, det_idx);
            track_matched[track_idx] = true;
            det_matched[det_idx] = true;
        }
    }
    
    return matches;
}

Track ByteTracker::createNewTrack(const Detection& det) {
    Track track;
    track.track_id = next_track_id_++;
    track.x1 = det.x1;
    track.y1 = det.y1;
    track.x2 = det.x2;
    track.y2 = det.y2;
    track.score = det.confidence;
    track.class_id = det.class_id;
    track.age = 0;
    track.hits = 1;
    return track;
}

void ByteTracker::updateTrack(Track& track, const Detection& det) {
    // Smooth update with exponential moving average
    constexpr float alpha = 0.7f;
    track.x1 = alpha * det.x1 + (1 - alpha) * track.x1;
    track.y1 = alpha * det.y1 + (1 - alpha) * track.y1;
    track.x2 = alpha * det.x2 + (1 - alpha) * track.x2;
    track.y2 = alpha * det.y2 + (1 - alpha) * track.y2;
    track.score = det.confidence;
    track.age = 0;
    track.hits++;
}

void ByteTracker::removeDeadTracks() {
    // Remove tracks that have been lost for too long
    tracked_tracks_.erase(
        std::remove_if(tracked_tracks_.begin(), tracked_tracks_.end(),
            [this](const Track& t) { return t.age > config_.track_buffer; }),
        tracked_tracks_.end()
    );
    
    lost_tracks_.erase(
        std::remove_if(lost_tracks_.begin(), lost_tracks_.end(),
            [this](const Track& t) { return t.age > config_.track_buffer; }),
        lost_tracks_.end()
    );
}

std::vector<TrackedObject> ByteTracker::update(const std::vector<Detection>& detections) {
    frame_id_++;
    
    // Separate high and low confidence detections
    std::vector<Detection> high_detections;
    std::vector<Detection> low_detections;
    
    for (const auto& det : detections) {
        if (det.confidence >= config_.track_high_thresh) {
            high_detections.push_back(det);
        } else if (det.confidence >= config_.track_low_thresh) {
            low_detections.push_back(det);
        }
    }
    
    // First association: tracked tracks with high confidence detections
    auto matches = linearAssignment(tracked_tracks_, high_detections, config_.match_thresh);
    
    std::vector<bool> track_matched(tracked_tracks_.size(), false);
    std::vector<bool> det_matched(high_detections.size(), false);
    
    // Update matched tracks
    for (const auto& [track_idx, det_idx] : matches) {
        updateTrack(tracked_tracks_[track_idx], high_detections[det_idx]);
        track_matched[track_idx] = true;
        det_matched[det_idx] = true;
    }
    
    // Unmatched high confidence detections -> new tracks
    std::vector<Track> new_tracks;
    for (size_t i = 0; i < high_detections.size(); ++i) {
        if (!det_matched[i]) {
            new_tracks.push_back(createNewTrack(high_detections[i]));
        }
    }
    
    // Collect unmatched tracks
    std::vector<Track> unmatched_tracks;
    for (size_t i = 0; i < tracked_tracks_.size(); ++i) {
        if (!track_matched[i]) {
            unmatched_tracks.push_back(tracked_tracks_[i]);
        }
    }
    
    // Second association: unmatched tracks with low confidence detections
    auto low_matches = linearAssignment(unmatched_tracks, low_detections, 0.5f);
    
    std::vector<bool> low_matched(low_detections.size(), false);
    for (const auto& [track_idx, det_idx] : low_matches) {
        updateTrack(unmatched_tracks[track_idx], low_detections[det_idx]);
        new_tracks.push_back(unmatched_tracks[track_idx]);
        low_matched[det_idx] = true;
    }
    
    // Age unmatched tracks
    for (size_t i = 0; i < tracked_tracks_.size(); ++i) {
        if (!track_matched[i]) {
            bool found_in_low = false;
            for (const auto& [track_idx, _] : low_matches) {
                if (unmatched_tracks[track_idx].track_id == tracked_tracks_[i].track_id) {
                    found_in_low = true;
                    break;
                }
            }
            if (!found_in_low) {
                tracked_tracks_[i].age++;
                if (tracked_tracks_[i].age <= config_.track_buffer) {
                    lost_tracks_.push_back(tracked_tracks_[i]);
                }
            }
        }
    }
    
    // Update tracked tracks list
    tracked_tracks_.clear();
    for (auto& track : new_tracks) {
        if (track.age == 0) {
            tracked_tracks_.push_back(track);
        }
    }
    for (const auto& [track_idx, _] : matches) {
        if (track_matched[track_idx]) {
            // Already in new_tracks via updateTrack
        }
    }
    
    // Rebuild tracked_tracks from all active tracks
    std::vector<Track> all_active;
    for (size_t i = 0; i < track_matched.size(); ++i) {
        if (track_matched[i]) {
            all_active.push_back(tracked_tracks_[i]);
        }
    }
    all_active.insert(all_active.end(), new_tracks.begin(), new_tracks.end());
    tracked_tracks_ = std::move(all_active);
    
    // Remove dead tracks
    removeDeadTracks();
    
    // Convert to output format
    std::vector<TrackedObject> output;
    output.reserve(tracked_tracks_.size());
    
    for (const auto& track : tracked_tracks_) {
        TrackedObject obj;
        obj.track_id = track.track_id;
        obj.x1 = track.x1;
        obj.y1 = track.y1;
        obj.x2 = track.x2;
        obj.y2 = track.y2;
        obj.confidence = track.score;
        obj.class_id = track.class_id;
        obj.age = track.age;
        output.push_back(obj);
    }
    
    return output;
}

} // namespace yolo_trt
