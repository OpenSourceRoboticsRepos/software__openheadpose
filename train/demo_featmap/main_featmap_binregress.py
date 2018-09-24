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
import argparse
import os
import scipy.io as sio
import mxnet.callback as callback
import callback
from AFLW_DatafeatIter_binregress import AFLW_DatafeatIter_binregress

N_EPOCH = 6  # total number of epochs
BATCH_SIZE = 32
EPOCH_SIZE = 2000 # number of batches in each epoch
CROP_SIZE = 128 # h and w of input data
DIM_SIZE = 128 # dim of input data

PI = 3.1415926
R_MAX = 3.12439
R_MIN = -3.11063
P_MAX = 1.57080
P_MIN =  -1.57080
Y_MAX = 2.93117
Y_MIN = -2.18298

ROOT_DIR = "data"
TRAIN_LIST_FILE = "train_list_noseeyes_gt_est_inter.txt"
VAL_LIST_FILE = "val_list_noseeyes_gt_est_inter.txt"
TEST_LIST_FILE = "test_list_noseeyes_gt_est_inter.txt"

eval_thresh = [10,20,30]
FTMP_DIR = "AFLW_output_featmap" # folder to contain feature maps
HTMP_DIR = "AFLW_output_heatmap" # folder to contain heatmaps

LR_SCHD = mx.lr_scheduler.FactorScheduler(step = 3650, factor = 0.1)
optimizer_params = {'learning_rate':0.1, 'momentum': 0.9,'wd':0.0005,'lr_scheduler':LR_SCHD} #


def main():

	bins = int(args.bins)
	sigma = np.float32(args.sigma)

	#-------------- network structure 1-----------------
	data = mx.symbol.Variable('data')
	conv1 = mx.symbol.Convolution(data=data,kernel=(9,9),num_filter=512,stride=(2,2),pad=(4,4),name='conv1')
	relu1 = mx.symbol.Activation(data=conv1, act_type='relu', name='relu1')
	conv2 = mx.symbol.Convolution(data=relu1,kernel=(9,9),num_filter=128,stride=(2,2),pad=(4,4),name='conv2')
	relu2 = mx.symbol.Activation(data=conv2, act_type='relu', name='relu2')
	pool = mx.symbol.Pooling(data=relu2,kernel=(9,9),stride=(2, 2),pad=(4,4),pool_type="max")
	flatten = mx.sym.Flatten(data=pool)
	fc1 = mx.symbol.FullyConnected(flatten, name='fc1', num_hidden=3*bins)
	reshape = mx.symbol.reshape(data=fc1,shape=(0,3,bins))
	l2 = mx.symbol.LinearRegressionOutput(reshape, name = 'l2')
	#---------------------------------------------------


	mod = mx.mod.Module(symbol = l2,
	                context=mx.gpu(0),
	                data_names=['data'],
	                label_names=['l2_label'])
	mod.bind(data_shapes=[('data', (BATCH_SIZE, DIM_SIZE, CROP_SIZE, CROP_SIZE))],
			label_shapes=[('l2_label',(BATCH_SIZE,3,bins))])
	mod.init_params()

	train_iter = AFLW_DatafeatIter_binregress(root_dir=ROOT_DIR,
							flist = TRAIN_LIST_FILE,
							sigma = sigma,
							bins = bins,
							batch_size=BATCH_SIZE,
							dim_size=DIM_SIZE,
							ftmp_dir = FTMP_DIR,
							htmp_dir = HTMP_DIR,
							# epoch_size=EPOCH_SIZE, # without it, the epoch_size will be training_num/batch_sz
							shuffle = True,
							crop_size = CROP_SIZE)

	val_iter = AFLW_DatafeatIter_binregress(root_dir=ROOT_DIR,
							flist = VAL_LIST_FILE,
							sigma = sigma,
							bins = bins,
							batch_size=BATCH_SIZE,
							dim_size=DIM_SIZE,  # dim of input data
							ftmp_dir = FTMP_DIR,
							htmp_dir = HTMP_DIR,
							shuffle = False,
							crop_size = CROP_SIZE)

	test_iter = AFLW_DatafeatIter_binregress(root_dir=ROOT_DIR,
							flist = TEST_LIST_FILE,
							sigma = sigma,
							bins = bins,
							batch_size=1,
							dim_size=DIM_SIZE,  # dim of input data
							ftmp_dir = FTMP_DIR,
							htmp_dir = HTMP_DIR,
							shuffle = False,
							crop_size = CROP_SIZE)

	eval_metrics = mx.metric.CompositeEvalMetric()
	# eval_metric1 = mx.metric.MSE()
	eval_metric2 = callback.angle_label_accuracy_soft(num_cls=bins,thresh=5,rotate='roll')
	eval_metric3 = callback.angle_label_accuracy_soft(num_cls=bins,thresh=5,rotate='pitch')
	eval_metric4 = callback.angle_label_accuracy_soft(num_cls=bins,thresh=5,rotate='yaw')

	eval_metric5 = callback.angle_label_mae(num_cls=bins,rotate='roll')
	eval_metric6 = callback.angle_label_mae(num_cls=bins,rotate='pitch')
	eval_metric7 = callback.angle_label_mae(num_cls=bins,rotate='yaw')


	for child_metric in [eval_metric2, eval_metric3, eval_metric4,
							eval_metric5, eval_metric6, eval_metric7]:
		eval_metrics.add(child_metric)


	print "training ..."
	mod.fit(train_data = train_iter,
        eval_data = val_iter,
        eval_metric = eval_metrics,
        optimizer_params = optimizer_params,
        num_epoch = N_EPOCH,
        batch_end_callback = callback.Speedometer(BATCH_SIZE,20))



	test_list_path = os.path.join(ROOT_DIR,TEST_LIST_FILE)
	with open(test_list_path) as f:
		print "loading test label ..."
		test_label = []
		lines = f.readlines()
		for line in lines:
			line_split = line.split(',')

			single_label = np.array(line_split[1:],dtype=np.float32)
			single_label = single_label*180/PI
			test_label.append(single_label)

		test_label = np.asarray(test_label)
		print "test data label loaded !"

	print "predicting ..."
	test_output = mod.predict(test_iter)
	test_output = test_output.asnumpy()
	sio.savemat('out_distr_'+str(bins)+'_'+str(sigma)+'.mat',{'output':test_output})
	test_output = test_output.argmax(2)

	# normalize back and convert to degrees
	base = 360/np.float32(bins)
	test_output[:,0] = (test_output[:,0]+0.5)*base-180
	test_output[:,1] = (test_output[:,1]+0.5)*base-180
	test_output[:,2] = (test_output[:,2]+0.5)*base-180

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


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Training parameters")
	parser.add_argument("--retrain", default=False,
                        help="True means continue training")
	parser.add_argument("--bins", default=360,
                        help="number of classification labels")
	parser.add_argument("--sigma", default=3,
                        help="number of classification labels")
	args = parser.parse_args()

	LOG_FILE_NAME = "traininglog_binreg_feat_hyperface_"+args.bins+"_"+args.sigma+".log"
	if os.path.exists(LOG_FILE_NAME):
		os.remove(LOG_FILE_NAME)
	logging.basicConfig(filename=LOG_FILE_NAME, level=logging.INFO)
	console = logging.StreamHandler()
	logging.getLogger().addHandler(console)
	main()
