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

# coding: utf-8
"""Callback functions that can be used to track various status during epoch."""
from __future__ import absolute_import

import logging
import math
import sys
import time
from mxnet.model import save_checkpoint
import mxnet
import numpy as np

PI = 3.1415926
R_MAX = 3.12439
R_MIN = -3.11063
P_MAX = 1.57080
P_MIN =  -1.57080
Y_MAX = 2.93117
Y_MIN = -2.18298

def module_checkpoint(mod, prefix, period=1, save_optimizer_states=False):
    """Callback to checkpoint Module to prefix every epoch.

    Parameters
    ----------
    mod : subclass of BaseModule
        The module to checkpoint.
    prefix : str
        The file prefix to checkpoint to
    period : int
        How many epochs to wait before checkpointing. Default is 1.
    save_optimizer_states : bool
        Whether to save optimizer states for continue training

    Returns
    -------
    callback : function
        The callback function that can be passed as iter_end_callback to fit.
    """
    period = int(max(1, period))
    # pylint: disable=unused-argument
    def _callback(iter_no, sym=None, arg=None, aux=None):
        """The checkpoint function."""
        if (iter_no + 1) % period == 0:
            mod.save_checkpoint(prefix, iter_no + 1, save_optimizer_states)
    return _callback

def do_checkpoint(prefix, period=1):
    """Callback to checkpoint the model to prefix every epoch.

    Parameters
    ----------
    prefix : str
        The file prefix to checkpoint to
    period : int
        How many epochs to wait before checkpointing. Default is 1.

    Returns
    -------
    callback : function
        The callback function that can be passed as iter_end_callback to fit.
    """
    period = int(max(1, period))
    def _callback(iter_no, sym, arg, aux):
        """The checkpoint function."""
        if (iter_no + 1) % period == 0:
            save_checkpoint(prefix, iter_no + 1, sym, arg, aux)
    return _callback


def angle_norm_back(angles):
    # normalize back and convert to degrees
    angles[:,0] = (angles[:,0]*(R_MAX-R_MIN)+R_MIN)*180/PI
    angles[:,1] = (angles[:,1]*(P_MAX-P_MIN)+P_MIN)*180/PI
    angles[:,2] = (angles[:,2]*(Y_MAX-Y_MIN)+Y_MIN)*180/PI

    return angles

def label_back2_angle(labels,num_cls):
    base = 360/np.float32(num_cls)
    labels[:,0] = (labels[:,0]+0.5)*base-180
    labels[:,1] = (labels[:,1]+0.5)*base-180
    labels[:,2] = (labels[:,2]+0.5)*base-180

    # labels = np.minimum(labels,180)
    return labels

def norm_label_back(label,norm_info):
    x0 = norm_info[:,2]-label[:,0]*norm_info[:,0]
    y0 = norm_info[:,3]-label[:,1]*norm_info[:,1]
    w = np.maximum(label[:,2]*norm_info[:,0],0)
    h = np.maximum(label[:,3]*norm_info[:,1],0)

    x0 = np.expand_dims(x0,1)

    y0 = np.expand_dims(y0,1)
    w = np.expand_dims(w,1)
    h = np.expand_dims(h,1)

    return np.concatenate((x0,y0,x0+w,y0+h),axis=1)

def norm_label_back_x0y0x1y1(label,norm_info):
    x0 = norm_info[:,2]-label[:,0]*norm_info[:,0]
    y0 = norm_info[:,3]-label[:,1]*norm_info[:,1]
    x1 = norm_info[:,2]+label[:,2]*norm_info[:,0]
    y1 = norm_info[:,3]+label[:,3]*norm_info[:,1]

    x0 = np.expand_dims(x0,1)
    y0 = np.expand_dims(y0,1)
    x1 = np.expand_dims(x1,1)
    y1 = np.expand_dims(y1,1)

    return np.concatenate((x0,y0,x1,y1),axis=1)

def calc_iou(box1,box2):
    # calculate iou between two boxes
    # box:[x_start,y_start,x_end,y_end]

    # assert (box1[:,0]<=box1[:,2]).sum()==box1.shape[0]
    # assert (box1[:,1]<=box1[:,3]).sum()==box1.shape[0]
    # assert (box2[:,0]<=box2[:,2]).sum()==box1.shape[0]
    # assert (box2[:,1]<=box2[:,3]).sum()==box1.shape[0]

    x_left = np.maximum(box1[:,0], box2[:,0])
    y_top = np.maximum(box1[:,1], box2[:,1])
    x_right = np.minimum(box1[:,2], box2[:,2])
    y_bottom = np.minimum(box1[:,3], box2[:,3])


    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    box1_area = (box1[:,2] - box1[:,0]) * (box1[:,3] - box1[:,1])
    box2_area = (box2[:,2] - box2[:,0]) * (box2[:,3] - box2[:,1])

    union_area = box1_area + box2_area - intersection_area
    zero_idx = np.logical_or(x_right < x_left , y_bottom < y_top)
    union_area[zero_idx]=1 # to avoid zero fenmu term
    iou_val = intersection_area / union_area
    iou_val[zero_idx]=0
    assert (iou_val >= 0.0).sum()==box1.shape[0]
    assert (iou_val <= 1.0).sum()==box1.shape[0]

    return iou_val


class angle_accuracy(mxnet.metric.EvalMetric):

    def __init__(self, thresh=5, rotate='roll'):
        super(angle_accuracy, self).__init__('angle_accuracy')
        self.thresh = thresh
        self.rotate = rotate

    def update(self, labels, preds):
        pred_angles = preds[0].asnumpy()
        # normalize back and convert to degrees
        # pred_angles[:,0] = (pred_angles[:,0]*(R_MAX-R_MIN)+R_MIN)*180/PI
        # pred_angles[:,1] = (pred_angles[:,1]*(P_MAX-P_MIN)+P_MIN)*180/PI
        # pred_angles[:,2] = (pred_angles[:,2]*(Y_MAX-Y_MIN)+Y_MIN)*180/PI
        pred_angles = angle_norm_back(pred_angles)

        labels = labels[0].asnumpy()
        # normalize back and convert to degrees
        # labels[:,0] = (labels[:,0]*(R_MAX-R_MIN)+R_MIN)*180/PI
        # labels[:,1] = (labels[:,1]*(P_MAX-P_MIN)+P_MIN)*180/PI
        # labels[:,2] = (labels[:,2]*(Y_MAX-Y_MIN)+Y_MIN)*180/PI
        labels = angle_norm_back(labels)

        diff = pred_angles - labels

        v = self.thresh
        roll_cnt = np.float32(np.logical_and(diff[:,0]>-v, diff[:,0]<v).sum())
        pitch_cnt = np.float32(np.logical_and(diff[:,1]>-v, diff[:,1]<v).sum())
        yaw_cnt = np.float32(np.logical_and(diff[:,2]>-v, diff[:,2]<v).sum())

        if self.rotate == 'roll':
            self.sum_metric += roll_cnt
        elif self.rotate == 'pitch':
            self.sum_metric += pitch_cnt
        else:
            self.sum_metric += yaw_cnt

        self.num_inst += pred_angles.shape[0]


class angle_mae(mxnet.metric.EvalMetric):
    def __init__(self, rotate='roll'):
        super(angle_mae, self).__init__('angle_mae')
        self.rotate = rotate

    def update(self, labels, preds):
        pred_angles = preds[0].asnumpy()
        # normalize back and convert to degrees
        pred_angles = angle_norm_back(pred_angles)

        labels = labels[0].asnumpy()
        # normalize back and convert to degrees
        labels = angle_norm_back(labels)

        diff = np.absolute(pred_angles - labels)

        diff_sum = diff.sum(0)
        if self.rotate == 'roll':
            self.sum_metric += diff_sum[0]
        elif self.rotate == 'pitch':
            self.sum_metric += diff_sum[1]
        else:
            self.sum_metric += diff_sum[2]

        self.num_inst += diff.shape[0]


class angle_label_mae(mxnet.metric.EvalMetric):
    def __init__(self, num_cls=10, rotate='roll'):
        super(angle_label_mae, self).__init__('angle_label_mae')
        self.rotate = rotate
        self.num_cls = num_cls

    def update(self, labels, preds):
        pred_angles = preds[0].asnumpy()
        pred_angles = pred_angles.argmax(2)
        pred_angles = label_back2_angle(pred_angles,self.num_cls)

        labels = labels[0].asnumpy()
        labels = labels.argmax(2)
        # normalize back and convert to degrees
        labels = label_back2_angle(labels,self.num_cls)

        diff = np.absolute(pred_angles - labels)

        diff_sum = diff.sum(0)
        if self.rotate == 'roll':
            self.sum_metric += diff_sum[0]
        elif self.rotate == 'pitch':
            self.sum_metric += diff_sum[1]
        else:
            self.sum_metric += diff_sum[2]

        self.num_inst += diff.shape[0]


class angle_label_accuracy(mxnet.metric.EvalMetric):

    def __init__(self, num_cls=10,thresh=5, rotate='roll'):
        super(angle_label_accuracy, self).__init__('angle_label_accuracy')
        self.thresh = thresh
        self.rotate = rotate
        self.num_cls = num_cls

    def update(self, labels, preds):
        pred_angles = preds[0].asnumpy()
        pred_angles = pred_angles.argmax(2)
        pred_angles = label_back2_angle(pred_angles,self.num_cls)

        labels = labels[0].asnumpy()
        labels = labels.argmax(2)
        labels = label_back2_angle(labels,self.num_cls)

        diff = pred_angles - labels

        v = self.thresh
        roll_cnt = np.float32(np.logical_and(diff[:,0]>-v, diff[:,0]<v).sum())
        pitch_cnt = np.float32(np.logical_and(diff[:,1]>-v, diff[:,1]<v).sum())
        yaw_cnt = np.float32(np.logical_and(diff[:,2]>-v, diff[:,2]<v).sum())

        if self.rotate == 'roll':
            self.sum_metric += roll_cnt
        elif self.rotate == 'pitch':
            self.sum_metric += pitch_cnt
        else:
            self.sum_metric += yaw_cnt

        self.num_inst += pred_angles.shape[0]



class angle_label_accuracy_soft(mxnet.metric.EvalMetric):

    def __init__(self, num_cls=10,thresh=5, rotate='roll'):
        super(angle_label_accuracy_soft, self).__init__('angle_label_accuracy_soft')
        self.thresh = thresh
        self.rotate = rotate
        self.num_cls = num_cls

    def update(self, labels, preds):
        pred_angles = preds[0].asnumpy()
        pred_angles = pred_angles.argmax(2)
        pred_angles = label_back2_angle(pred_angles,self.num_cls)

        labels = labels[0].asnumpy()
        labels = labels.argmax(2)
        labels = label_back2_angle(labels,self.num_cls)

        diff = pred_angles - labels

        v = self.thresh
        roll_cnt = np.float32(np.logical_and(diff[:,0]>-v, diff[:,0]<v).sum())
        pitch_cnt = np.float32(np.logical_and(diff[:,1]>-v, diff[:,1]<v).sum())
        yaw_cnt = np.float32(np.logical_and(diff[:,2]>-v, diff[:,2]<v).sum())

        if self.rotate == 'roll':
            self.sum_metric += roll_cnt
        elif self.rotate == 'pitch':
            self.sum_metric += pitch_cnt
        else:
            self.sum_metric += yaw_cnt

        self.num_inst += pred_angles.shape[0]


class iou(mxnet.metric.EvalMetric):
    def __init__(self):
        super(iou, self).__init__('iou')
    def update(self, labels, preds):
        full_labels = labels[0].asnumpy()
        norm_info = full_labels[:,-4:]
        labels = full_labels[:,:4]

        preds = preds[0].asnumpy()

        coords_gt = norm_label_back(labels,norm_info)
        coords_est = norm_label_back(preds,norm_info)

        iou_val = calc_iou(coords_gt,coords_est)

        self.sum_metric += iou_val.sum()
        self.num_inst += iou_val.shape[0]

class iou_x0y0x1y1(mxnet.metric.EvalMetric):
    def __init__(self):
        super(iou_x0y0x1y1, self).__init__('iou_x0y0x1y1')
    def update(self, labels, preds):
        full_labels = labels[0].asnumpy()
        norm_info = full_labels[:,-4:]
        labels = full_labels[:,:4]

        preds = preds[0].asnumpy()

        coords_gt = norm_label_back_x0y0x1y1(labels,norm_info)
        coords_est = norm_label_back_x0y0x1y1(preds,norm_info)

        iou_val = calc_iou(coords_gt,coords_est)

        self.sum_metric += iou_val.sum()
        self.num_inst += iou_val.shape[0]

class MSELoss(mxnet.metric.EvalMetric):
    """Calculate accuracy"""

    def __init__(self):
        super(MSELoss, self).__init__('mseloss')

    def update(self, labels, preds):
        preds = preds[0].asnumpy()
        full_labels = labels[0].asnumpy()
        labels = full_labels[:,:4]
        loss_value = labels-preds
        loss_value = np.sum(np.square(loss_value))
        self.sum_metric += loss_value
        self.num_inst += preds.shape[0]

        # labels = labels[0].asnumpy()
        # self.sum_metric += preds
        # valid_index = labels != 255
        # self.num_inst += valid_index.sum()

        # when output is prediction, not loss value, and no ignore value:
        # preds = preds[0].asnumpy()
        # labels = labels[0].asnumpy()
        # loss_value = labels-preds
        # loss_value = np.sum(np.square(loss_value))
        # self.sum_metric += loss_value
        # self.num_inst += labels.size



class Accuracy(mxnet.metric.EvalMetric):
    """Calculate accuracy"""

    def __init__(self, ignored_label=255):
        self.ignored_label = ignored_label
        super(Accuracy, self).__init__('accuracy')

    def update(self, labels, pred_labels):
        pred_labels = pred_labels[0].asnumpy()
        pred_labels = pred_labels.reshape(pred_labels.shape[0],pred_labels.shape[1],-1)
        pred_labels = pred_labels.argmax(1)
        labels = labels[0].asnumpy()
        assert pred_labels.shape == labels.shape
        valid_index = labels != self.ignored_label
        self.sum_metric += (labels[valid_index] == pred_labels[valid_index]).sum()
        self.num_inst += valid_index.sum()


class Loss(mxnet.metric.EvalMetric):
    """Calculate Loss"""

    def __init__(self, ignored_label=255):
        super(Loss, self).__init__('loss')
        self.ignored_label = ignored_label

    def update(self, labels, outputs):
        valid_index = labels != self.ignored_label
        prob = np.swapaxes(outputs, 0, 1)
        assert prob.shape[1:] == labels.shape
        prob = prob[:, valid_index]
        labels = labels[valid_index]
        loss = np.sum(-np.log(prob[labels, np.arange(len(labels))]))
        self.sum_metric += loss
        self.num_inst += valid_index.sum()
