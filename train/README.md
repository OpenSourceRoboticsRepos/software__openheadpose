This folder contains the demo code for the training and evaluation of
head pose estimation as proposed in:

```
@inproceedings{cao2018leveraging,
author={Y. Cao and O. Can{\'e}vet and J.-M. Odobez},
booktitle={2018 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
title={Leveraging Convolutional Pose Machines for Fast and Accurate Head Pose Estimation},
year={2018},
volume={},
number={},
pages={},
keywords={},
doi={},
ISSN={},
month={Sept},}
```

# MXNet installation

The code is based on the MXNet. Before the evaluation, you first need
to install MXNet.

1. Download the latest version of MXNet from https://github.com/apache/incubator-mxnet.git

2. Install cuda-8.0, cudnn-5.x, and openblas.

3. Export the related paths, by excuting a `*.sh` file like this:
```bash
#!/bin/bash
CUDA_PATH=/path/to/your/cuda
OPENBLAS_PATH=/path/to/your/openblas
CUDNN_PATH=/path/to/your/cudnn
export PATH=${CUDA_PATH}/bin:${OPENBLAS_PATH}/bin:$PATH
export LD_LIBRARY_PATH=${CUDA_PATH}/lib64/:${OPENBLAS_PATH}/lib:$LD_LIBRARY_PATH
export CPATH=${CUDNN_PATH}/include:${CUDA_PATH}/include:${OPENBLAS_PATH}/include:$CPATH
export LIBRARY_PATH=${CUDNN_PATH}/lib64:${CUDA_PATH}/lib64/stubs:${CUDA_PATH}/lib64:$LIBRARY_PATH
```

4. Configure the `mxnet-main/make/config.mk` file:
```
set USE_CUDA=1,
set USE_CUDA_PATH=/path/to/your/cuda
set USE_CUDNN=1
set USE_OPENCV=0
```

5. Under the folder `mxnet-main/`, execute
```bash
make -j $(nproc)
```

6. Install the python binding:
```bash
cd python
pip install --upgrade pip
pip install -e .
```

7. After the above steps, you can validate your installation in Python by executing:
```python
import mxnet as mx
a = mx.nd.ones((2, 3), mx.gpu())
b = a * 2 + 1
b.asnumpy()
```
this should gives you the output:
```
array([[ 3.,  3.,  3.],
       [ 3.,  3.,  3.]], dtype=float32)
```

8. More details are at https://mxnet.incubator.apache.org/install/


# Preprocess

Before using our code, you will need to process the AFLW dataset.

1. Crop and resize the images:
<!-- Add space so that gitlab continues numbered list -->
   You can find two `*.m` files under folder "preprocess". These two
   files are used to crop faces with context and resize faces into a
   reasonable size. Specifically, for images with one face annotated,
   the file "resize_single_faces.m" resize the whole image into a
   reasonable size. For images with multiple faces annotated, the file
   "rectify_contex_mult_faces.m" crop each face with maximum possible
   context and resize the face.

2. Obtain the keypoint positions using the convolutional pose machines (CPMs)
<!-- Add space so that gitlab continues numbered list -->
   We apply the MXNet version of CPM, which is available [here]
   (https://github.com/dragonfly90/mxnet_Realtime_Multi-Person_Pose_Estimation). Please
   refer to this to obtain the positions of facial keypoints. Then you
   can normalize the coordinates as described in Eq.(1) the paper. For
   the PPCA, we directly apply the matlab built-in function.

3. Obtain the heat/feature maps.
<!-- Add space so that gitlab continues numbered list -->
   Please refer to the aforementioned CPM code to obtain the heat/feature maps.


# Using the code

Now you can use our code to train and evaluate head pose estimation
models. Folder `demo_coords` contains the training/evaluation codes
that take as input keypoint coordinates. Folder `demo_heatmap`
contains the training/evaluation codes that take as input heatmaps
(confidence maps), and the folder `demo_featmap` contains the
training/evaluation codes that take as input feature maps.

1. demo_coords
<!-- Add space so that gitlab continues numbered list -->
  You can simply run `main_coord.py` to train and evaluate the model
  without any input arguments. The evaluatation process will be done
  after the training process.

2. demo_heatmap
<!-- Add space so that gitlab continues numbered list -->
  You can simply run `main_heatmap.py` to train the model without any
  input arguments, the evaluatation process will be done after the
  training process. If you want to train with angle likelihood
  regression, you can run `main_heatmap_binregress.py` with two input
  arguments. "bins" is the number of discretizing bins, and "sigma" is
  the sigma of gaussion distribution. The cropping scheme (CPM
  estimation or ground-truth based) is determined in
  `AFLW_DataIter_htmp.py` and `AFLW_DataIter_binregress.py`.

3. demo_featmap
<!-- Add space so that gitlab continues numbered list -->
  Similar with the aforementioned, you can simply run
  `main_featmap.py` and `main_featmap_binregress.py`.
