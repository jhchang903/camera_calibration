# Camera calibration

1. run camera_calibration to calculate intrinsics and extrinsics (use the corner of the chessboard as world origin)
```
mkdir build
cd build
cmake ..
cd ..
./build/camera_calibration
```

after running the program, you will derive a extrinsics.yml and a calibration.yml

2. run visualize_poses.py to visualize camera pose of each image
```
python visualize_poses.py extrinsics.yml calibration.yml
```

![Camera pose](camera_pose.png)
