<img src="./doc/banner.jpg" alt="" width="100%"/>

# Head pose estimation from OpenPose output

<img src="./doc/aflw-image00082.jpg" alt="" height="300px"/>
<img src="./doc/ski.jpg" alt="" height="300px"/>

## Installation of OpenPose

```bash
git clone https://github.com/CMU-Perceptual-Computing-Lab/openpose
cd openpose
mkdir build
cd build
cmake -DCMAKE_INSTALL_PREFIX=./install -DDOWNLOAD_BODY_25_MODEL=ON -DDOWNLOAD_BODY_COCO_MODEL=ON -DDOWNLOAD_FACE_MODEL=OFF -DDOWNLOAD_HAND_MODEL=OFF ..
make -j $(nproc)
make install
```

## Code compilation

If OpenPose is compiled and installed in
`<path-to-openpose>/build/install`, then run

```bash
mkdir build
cd build
cmake -DOpenPose_PATH=<path-to-openpose>/build/install ..
make
```

## How to run the `demo` on images


```bash
# In openheadpose/build
GLOG_minloglevel=2 ./examples/demo -M <path-to-openpose>/models/ \
                                   -E <path-to-openheadpose>/models/ \
                                   -P BODY_25 \
                                   --draw-head-pose \
                                   --draw-openpose-limbs \
                                   --pwd /tmp \
                                   ../data/*.jpg
```

## How to run the `demo` with the webcam

You can specify the index of the webcam (usually 0 for the default)
one.

```bash
# In openheadpose/build
GLOG_minloglevel=2 ./examples/demo -M <path-to-openpose>/models/ \
                                   -E <path-to-openheadpose>/models/ \
                                   -P BODY_25 \
                                   --draw-head-pose \
                                   --draw-openpose-limbs \
                                   --camera 0
```

# Citation

```
@inproceedings{cao2018leveraging,
author={Y. Cao and O. Can{\'e}vet and J.-M. Odobez},
booktitle={2018 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
title={Leveraging Convolutional Pose Machines for Fast and Accurate Head Pose Estimation},
year={2018},
volume={},
number={},
pages={1089-1094},
keywords={},
doi={10.1109/IROS.2018.8594223},
ISSN={2153-0866},
month={Oct},}
```
