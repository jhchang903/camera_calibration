#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <vector>
#include <filesystem>

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

int main(int argc, char** argv) {
    // Chessboard dimensions (inner corners)
    const int BOARD_WIDTH = 9;
    const int BOARD_HEIGHT = 6;
    const float SQUARE_SIZE = 150.0f; // mm or any unit
    
    Size boardSize(BOARD_WIDTH, BOARD_HEIGHT);
    
    // Get image directory from command line or use default
    string imageDir = "calibration_images";
    if(argc > 1) {
        imageDir = argv[1];
    }
    
    cout << "Camera Calibration Program" << endl;
    cout << "===========================" << endl;
    cout << "Loading images from: " << imageDir << endl << endl;
    
    // Check if directory exists
    if(!fs::exists(imageDir)) {
        cerr << "Error: Directory '" << imageDir << "' does not exist!" << endl;
        cerr << "Usage: " << argv[0] << " [image_directory]" << endl;
        return -1;
    }
    
    // Prepare object points
    vector<Point3f> objPoints;
    for(int i = 0; i < BOARD_HEIGHT; i++) {
        for(int j = 0; j < BOARD_WIDTH; j++) {
            objPoints.push_back(Point3f(j * SQUARE_SIZE, i * SQUARE_SIZE, 0));
        }
    }
    
    // Storage for calibration data
    vector<vector<Point3f>> objectPoints;
    vector<vector<Point2f>> imagePoints;
    vector<string> successfulImages;
    
    Size imageSize;
    int processedCount = 0;
    int successCount = 0;
    
    // Process all images in directory
    for(const auto& entry : fs::directory_iterator(imageDir)) {
        if(!entry.is_regular_file()) continue;
        
        string ext = entry.path().extension().string();
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        
        if(ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".bmp") {
            continue;
        }
        
        string imagePath = entry.path().string();
        Mat image = imread(imagePath);
        
        if(image.empty()) {
            cout << "Warning: Could not read " << imagePath << endl;
            continue;
        }
        
        processedCount++;
        
        if(imageSize.width == 0) {
            imageSize = image.size();
        }
        
        Mat gray;
        cvtColor(image, gray, COLOR_BGR2GRAY);
        
        // Find chessboard corners
        vector<Point2f> corners;
        bool found = findChessboardCorners(gray, boardSize, corners,
            CALIB_CB_ADAPTIVE_THRESH | CALIB_CB_NORMALIZE_IMAGE | CALIB_CB_FAST_CHECK);
        
        if(found) {
            // Refine corner positions
            cornerSubPix(gray, corners, Size(11, 11), Size(-1, -1),
                TermCriteria(TermCriteria::EPS + TermCriteria::COUNT, 30, 0.1));
            
            imagePoints.push_back(corners);
            objectPoints.push_back(objPoints);
            successfulImages.push_back(imagePath);
            successCount++;
            
            // Draw corners
            drawChessboardCorners(image, boardSize, corners, found);
            
            cout << "✓ Found pattern in: " << entry.path().filename().string() << endl;
            
            // Show the image with detected corners
            imshow("Detected Corners", image);
            waitKey(100);
        } else {
            cout << "✗ No pattern found in: " << entry.path().filename().string() << endl;
        }
    }
    
    destroyAllWindows();
    
    cout << "\nProcessing summary:" << endl;
    cout << "Images processed: " << processedCount << endl;
    cout << "Patterns detected: " << successCount << endl;
    
    if(successCount < 3) {
        cerr << "\nError: Need at least 3 images with detected patterns for calibration!" << endl;
        return -1;
    }
    
    cout << "\nCalibrating camera..." << endl;
    
    // Calibrate camera
    Mat cameraMatrix, distCoeffs;
    vector<Mat> rvecs, tvecs;
    
    double rms = calibrateCamera(objectPoints, imagePoints, imageSize,
        cameraMatrix, distCoeffs, rvecs, tvecs);
    
    cout << "\n========================================" << endl;
    cout << "Calibration complete!" << endl;
    cout << "========================================" << endl;
    cout << "RMS reprojection error: " << rms << " pixels" << endl;
    cout << "\nCamera Matrix:" << endl << cameraMatrix << endl;
    cout << "\nDistortion Coefficients:" << endl << distCoeffs << endl;
    
    // Save calibration data
    FileStorage fs("calibration.yml", FileStorage::WRITE);
    fs << "camera_matrix" << cameraMatrix;
    fs << "distortion_coefficients" << distCoeffs;
    fs << "rms_error" << rms;
    fs << "image_width" << imageSize.width;
    fs << "image_height" << imageSize.height;
    fs << "board_width" << BOARD_WIDTH;
    fs << "board_height" << BOARD_HEIGHT;
    fs << "square_size" << SQUARE_SIZE;
    fs.release();
    
    cout << "\nCalibration data saved to 'calibration.yml'" << endl;
    
    // Compute and save extrinsic parameters for each image
    cout << "\nComputing extrinsic parameters..." << endl;
    cout << "World origin: Top-left corner of chessboard" << endl;
    cout << "========================================" << endl;
    
    FileStorage fs_ext("extrinsics.yml", FileStorage::WRITE);
    fs_ext << "images" << "[";
    
    for(size_t i = 0; i < successfulImages.size(); i++) {
        Mat rvec, tvec;
        solvePnP(objectPoints[i], imagePoints[i], cameraMatrix, distCoeffs, rvec, tvec);
        
        // Convert rotation vector to rotation matrix
        Mat R;
        Rodrigues(rvec, R);
        
        fs_ext << "{";
        fs_ext << "image_path" << successfulImages[i];
        fs_ext << "rotation_vector" << rvec;
        fs_ext << "rotation_matrix" << R;
        fs_ext << "translation_vector" << tvec;
        fs_ext << "}";
        
        cout << "\nImage " << (i+1) << ": " << fs::path(successfulImages[i]).filename().string() << endl;
        cout << "Rotation vector (rvec):" << endl << rvec.t() << endl;
        cout << "Translation vector (tvec):" << endl << tvec.t() << endl;
        cout << "Rotation matrix (R):" << endl << R << endl;
        
        // Camera position in world coordinates
        Mat camPos = -R.t() * tvec;
        cout << "Camera position in world frame: " << camPos.t() << endl;
    }
    
    fs_ext << "]";
    fs_ext.release();
    
    cout << "\n========================================" << endl;
    cout << "Extrinsic parameters saved to 'extrinsics.yml'" << endl;
    
    // Show undistorted results
    cout << "\nGenerating undistorted images..." << endl;
    cout << "Press any key to view next image, ESC to exit" << endl;
    
    Mat map1, map2;
    initUndistortRectifyMap(cameraMatrix, distCoeffs, Mat(),
        getOptimalNewCameraMatrix(cameraMatrix, distCoeffs, imageSize, 1, imageSize, 0),
        imageSize, CV_16SC2, map1, map2);
    
    for(const string& imgPath : successfulImages) {
        Mat image = imread(imgPath);
        Mat undistorted;
        remap(image, undistorted, map1, map2, INTER_LINEAR);
        
        Mat combined;
        hconcat(image, undistorted, combined);
        
        putText(combined, "Original", Point(10, 30), 
            FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 0), 2);
        putText(combined, "Undistorted", Point(image.cols + 10, 30), 
            FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 0), 2);
        
        imshow("Original vs Undistorted", combined);
        
        int key = waitKey(0);
        if(key == 27) break; // ESC
    }
    
    return 0;
}
