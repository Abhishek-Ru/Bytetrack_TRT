#include "pipeline.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <iomanip>

using namespace yolo_trt;

void printUsage(const char* program_name) {
    std::cout << "Usage: " << program_name << " <engine_file> <video_source>" << std::endl;
    std::cout << "  engine_file: Path to TensorRT engine (.engine file)" << std::endl;
    std::cout << "  video_source: Path to video file or camera index (0 for default camera)" << std::endl;
    std::cout << std::endl;
    std::cout << "Example:" << std::endl;
    std::cout << "  " << program_name << " yolov8n.engine video.mp4" << std::endl;
    std::cout << "  " << program_name << " yolov8n.engine 0" << std::endl;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        printUsage(argv[0]);
        return 1;
    }
    
    const std::string engine_path = argv[1];
    const std::string video_source = argv[2];
    
    // Configure pipeline
    PipelineConfig config;
    config.input_width = 640;
    config.input_height = 640;
    config.conf_threshold = 0.25f;
    config.iou_threshold = 0.45f;
    config.max_detections = 300;
    
    // ByteTrack parameters
    config.track_high_thresh = 0.6f;
    config.track_low_thresh = 0.1f;
    config.match_thresh = 0.8f;
    config.track_buffer = 30;
    
    std::cout << "Initializing tracking pipeline..." << std::endl;
    std::cout << "  Engine: " << engine_path << std::endl;
    std::cout << "  Video source: " << video_source << std::endl;
    
    // Create pipeline
    TrackingPipeline pipeline(engine_path, config);
    
    if (!pipeline.initialize()) {
        std::cerr << "Failed to initialize pipeline" << std::endl;
        return 1;
    }
    
    // Open video source
    cv::VideoCapture cap;
    
    // Try to parse as camera index
    try {
        int camera_idx = std::stoi(video_source);
        cap.open(camera_idx);
    } catch (...) {
        // Not a number, treat as file path
        cap.open(video_source);
    }
    
    if (!cap.isOpened()) {
        std::cerr << "Failed to open video source: " << video_source << std::endl;
        return 1;
    }
    
    const int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int frame_height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const double fps = cap.get(cv::CAP_PROP_FPS);
    
    std::cout << "Video opened successfully:" << std::endl;
    std::cout << "  Resolution: " << frame_width << "x" << frame_height << std::endl;
    std::cout << "  FPS: " << fps << std::endl;
    std::cout << std::endl;
    std::cout << "Processing frames... (Press 'q' to quit)" << std::endl;
    std::cout << std::endl;
    
    cv::Mat frame;
    int frame_count = 0;
    double total_inference_time = 0.0;
    double total_tracking_time = 0.0;
    
    // Performance measurement window
    constexpr int STATS_WINDOW = 30;
    
    while (true) {
        // Read frame
        if (!cap.read(frame)) {
            std::cout << "End of video" << std::endl;
            break;
        }
        
        // Process frame through pipeline
        auto tracked_objects = pipeline.processFrame(frame);
        
        frame_count++;
        total_inference_time += pipeline.getLastInferenceTime();
        total_tracking_time += pipeline.getLastTrackingTime();
        
        // Print statistics every STATS_WINDOW frames
        if (frame_count % STATS_WINDOW == 0) {
            const double avg_inference = total_inference_time / STATS_WINDOW;
            const double avg_tracking = total_tracking_time / STATS_WINDOW;
            const double avg_total = avg_inference + avg_tracking;
            const double effective_fps = 1000.0 / avg_total;
            
            std::cout << std::fixed << std::setprecision(2);
            std::cout << "Frame " << std::setw(6) << frame_count 
                      << " | Inference: " << std::setw(6) << avg_inference << " ms"
                      << " | Tracking: " << std::setw(5) << avg_tracking << " ms"
                      << " | Total: " << std::setw(6) << avg_total << " ms"
                      << " | FPS: " << std::setw(5) << effective_fps
                      << " | Tracks: " << tracked_objects.size()
                      << std::endl;
            
            total_inference_time = 0.0;
            total_tracking_time = 0.0;
        }
        
        // Visualize results (enabled by default, use --no-display to disable)
        bool display_enabled = true;  // Change to false to disable display
        bool save_video = false;       // Change to true to save output video
        
        if (display_enabled || save_video) {
            for (const auto& obj : tracked_objects) {
                // Draw bounding box
                cv::rectangle(frame, 
                             cv::Point(obj.x1, obj.y1), 
                             cv::Point(obj.x2, obj.y2),
                             cv::Scalar(0, 255, 0), 2);
                
                // Draw track ID and confidence
                std::string label = "ID:" + std::to_string(obj.track_id) + 
                                   " " + std::to_string(static_cast<int>(obj.confidence * 100)) + "%";
                cv::putText(frame, label, 
                           cv::Point(obj.x1, obj.y1 - 5),
                           cv::FONT_HERSHEY_SIMPLEX, 0.5, 
                           cv::Scalar(0, 255, 0), 2);
            }
            
            if (display_enabled) {
                cv::imshow("Tracking", frame);
                
                if (cv::waitKey(1) == 'q') {
                    break;
                }
            }
        }
    }
    
    std::cout << std::endl;
    std::cout << "Processing complete. Total frames: " << frame_count << std::endl;
    
    return 0;
}
