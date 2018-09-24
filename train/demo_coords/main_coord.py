"""
OpenHeadPose estimates the head pose of a person from the heat maps
of the OpenPose output.

Copyright (2018) Idiap Research Institute, http://www.idiap.ch/
Written by Yuanzhouhan Cao <yuanzhouhan.cao@idiap.ch>

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

1. Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

import mxnet as mx
import numpy as np
import logging
import os
import scipy.io as sio
import mxnet.callback as callback
import callback

N_EPOCH = 200
BATCH_SIZE = 32
ROOT_DIR = "data"
TRAIN_LIST_FILE = "train_list_noseeyes_gt_est_inter.txt"
VAL_LIST_FILE = "val_list_noseeyes_gt_est_inter.txt"
TEST_LIST_FILE = "test_list_noseeyes_gt_est_inter.txt"

PI = 3.1415926
R_MAX = 3.12439
R_MIN = -3.11063
P_MAX = 1.57080
P_MIN =  -1.57080
Y_MAX = 2.93117
Y_MIN = -2.18298

eval_thresh = [10,20,30]

optimizer_params = {'learning_rate':0.1, 'momentum': 0.9}

def norm_label(single_label):

    single_label[0] = (single_label[0]-R_MIN)/(R_MAX-R_MIN)
    single_label[1] = (single_label[1]-P_MIN)/(P_MAX-P_MIN)
    single_label[2] = (single_label[2]-Y_MIN)/(Y_MAX-Y_MIN)

    return single_label

# ----------- training data iterator -----------------
train_list_path = os.path.join(ROOT_DIR,TRAIN_LIST_FILE)
with open(train_list_path) as f:
    print "loading training data ..."
    train_data = []
    train_label = []
    lines = f.readlines()
    for line in lines:
        line_split = line.split(',')

        if not os.path.exists(os.path.join(ROOT_DIR,line_split[0])):
            continue

        single_data = sio.loadmat(os.path.join(ROOT_DIR,line_split[0]))
        single_data = single_data['one_coord_norm']
        train_data.append(single_data)

        single_label = np.array(line_split[1:],dtype=np.float32)
        single_label = norm_label(single_label)
        train_label.append(single_label)

    train_data = np.asarray(train_data)
    train_data = np.squeeze(train_data)

    train_label = np.asarray(train_label)
    print "training data loaded !"
train_iter = mx.io.NDArrayIter(data = train_data,
                            label = train_label,
                            batch_size = BATCH_SIZE,
                            data_name = 'data',
                            label_name='l2_label',
                            shuffle = True)
#--------------------------------------------------


# ------------ validation data iterator -----------
val_list_path = os.path.join(ROOT_DIR,TEST_LIST_FILE)
with open(val_list_path) as f:
    print "loading validation data ..."
    val_data = []
    val_label = []
    lines = f.readlines()
    for line in lines:
        line_split = line.split(',')

        if not os.path.exists(os.path.join(ROOT_DIR,line_split[0])):
            continue

        single_data = sio.loadmat(os.path.join(ROOT_DIR,line_split[0]))
        single_data = single_data['one_coord_norm']
        val_data.append(single_data)

        single_label = np.array(line_split[1:],dtype=np.float32)
        single_label = norm_label(single_label)
        val_label.append(single_label)

    val_data = np.asarray(val_data)
    val_data = np.squeeze(val_data)

    val_label = np.asarray(val_label)
    print "validation data loaded !"
val_iter = mx.io.NDArrayIter(data = val_data,
                            label = val_label,
                            batch_size = BATCH_SIZE,
                            data_name = 'data',
                            label_name='l2_label',
                            shuffle = False)
#--------------------------------------------------


# ------------ test data iterator -----------
test_list_path = os.path.join(ROOT_DIR,TEST_LIST_FILE)
with open(test_list_path) as f:
    print "loading test data ..."
    test_data = []
    test_label = []
    lines = f.readlines()
    for line in lines:
        line_split = line.split(',')

        if not os.path.exists(os.path.join(ROOT_DIR,line_split[0])):
            continue

        single_data = sio.loadmat(os.path.join(ROOT_DIR,line_split[0]))
        single_data = single_data['one_coord_norm']
        test_data.append(single_data)

        single_label = np.array(line_split[1:],dtype=np.float32)
        single_label = single_label*180/PI
        test_label.append(single_label)

    test_data = np.asarray(test_data)
    test_data = np.squeeze(test_data)

    test_label = np.asarray(test_label)
    print "test data loaded !"
test_iter = mx.io.NDArrayIter(data = test_data,
                            label = test_label,
                            data_name = 'data',
                            label_name='l2_label')
#--------------------------------------------------


#-------------- network structure -----------------
data = mx.symbol.Variable('data')
fc1 = mx.symbol.FullyConnected(data, name='fc1', num_hidden=64)
act1 = mx.symbol.Activation(fc1, name='relu1', act_type="relu")
fc2 = mx.symbol.FullyConnected(act1, name = 'fc2', num_hidden=128)
act2 = mx.symbol.Activation(fc2, name='relu2', act_type="relu")
fc5 = mx.symbol.FullyConnected(act2, name='fc5', num_hidden=3)
l2 = mx.symbol.LinearRegressionOutput(fc5, name = 'l2')
#---------------------------------------------------

mod = mx.mod.Module(symbol = l2,
                    context=mx.gpu(0),
                    data_names=['data'],
                    label_names=['l2_label'])

eval_metrics = mx.metric.CompositeEvalMetric()
eval_metric1 = mx.metric.MSE()
eval_metric2 = callback.angle_accuracy(thresh=5,rotate='roll')
eval_metric3 = callback.angle_accuracy(thresh=5,rotate='pitch')
eval_metric4 = callback.angle_accuracy(thresh=5,rotate='yaw')
for child_metric in [eval_metric1, eval_metric2, eval_metric3, eval_metric4]:
    eval_metrics.add(child_metric)

logging.basicConfig(level=logging.DEBUG)
mod.fit(train_data = train_iter,
        eval_data = val_iter,
        eval_metric = eval_metrics,
        optimizer_params = optimizer_params,
        num_epoch = N_EPOCH,
        batch_end_callback = callback.Speedometer(BATCH_SIZE,200))

mod.save_checkpoint("HPE_coords_5kpts_ppca8",N_EPOCH)
print "predicting ..."
test_output = mod.predict(test_iter)
test_output = test_output.asnumpy()

# normalize back and convert to degrees
test_output[:,0] = (test_output[:,0]*(R_MAX-R_MIN)+R_MIN)*180/PI
test_output[:,1] = (test_output[:,1]*(P_MAX-P_MIN)+P_MIN)*180/PI
test_output[:,2] = (test_output[:,2]*(Y_MAX-Y_MIN)+Y_MIN)*180/PI

diff = test_output-test_label
diff_mae = np.absolute(test_output-test_label)
test_angle_mae=diff_mae.sum(0)/diff_mae.shape[0]
all_test_cnt = np.float32(test_output.shape[0])
for i in eval_thresh:
    v = i/2

    roll_cnt = np.float32(np.logical_and(diff[:,0]>-v, diff[:,0]<v).sum())
    pitch_cnt = np.float32(np.logical_and(diff[:,1]>-v, diff[:,1]<v).sum())
    yaw_cnt = np.float32(np.logical_and(diff[:,2]>-v, diff[:,2]<v).sum())

    logging.info('---Threshold [%d]------\nroll:%.4f\npitch:%.4f\nyaw:%.4f\n',i,
        roll_cnt/all_test_cnt, pitch_cnt/all_test_cnt, yaw_cnt/all_test_cnt)

logging.info('MAE_roll %.4f\n MAE_pitch %.4f\n MAE_yaw %.4f\n',
        test_angle_mae[0],test_angle_mae[1],test_angle_mae[2])
