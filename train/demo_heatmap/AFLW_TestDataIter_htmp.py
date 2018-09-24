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

import numpy as np
from mxnet.io import DataIter, DataBatch
import mxnet as mx
from PIL import Image
import random
import time
import os
import logging
import scipy.io as sio
import cv2 as cv
import callback

PI = 3.1415926
R_MAX = 3.12439
R_MIN = -3.11063
P_MAX = 1.57080
P_MIN =  -1.57080
Y_MAX = 2.93117
Y_MIN = -2.18298

GT_RECT_FILE = "aflw_gt_resized_facerect.mat"

class AFLW_TestDataIter_htmp(DataIter):

    def __init__(self, root_dir,
                flist,
                batch_size,dim_size,
                htmp_dir,
                epoch_size=0,
                shuffle=False,
                crop_size=128,
                ):
        self.batch_size = batch_size
        self.dim_size = dim_size
        self.root_dir = root_dir
        self.flist = flist
        self.shuffle = shuffle
        self.crop_size = crop_size
        self.htmp_dir = htmp_dir
        self.load_gtlist()
        self.data_num = len(self.gtlist)
        if epoch_size==0:
            self.epoch_size = round(self.data_num/self.batch_size)
        else:
            self.epoch_size = epoch_size

        gt_file = sio.loadmat(self.root_dir+'/'+GT_RECT_FILE)
        self.gt_file = np.squeeze(gt_file['gt_face_rect'])

        self.cursor = 0
        self.batch_count = 0
        self.reset_list()

    def load_gtlist(self):
        flist_path = os.path.join(self.root_dir,self.flist)
        with open(flist_path) as f:
            self.gtlist = []
            lines = f.readlines()
            for line in lines:
                line_split = line.split(',')
                single_path = os.path.join(self.root_dir,line_split[0])
                single_gt = np.array(line_split[1:],dtype=np.float32)
                self.gtlist.append((single_path,single_gt))

    def get_data(self):
        featmaps = []
        labels = []
        for i in range(self.batch_size):

            if self.cursor + 1 <= self.data_num:

                file = self.gtlist[self.cursor]
                idx = int(file[0][-10:-4])
                one_rect_gt = self.gt_file[idx]
                faceid = int(one_rect_gt['faceid'])

                heatmap = sio.loadmat(self.root_dir+'/'+self.htmp_dir+'/'+"%06d%s"%(faceid,'.mat'))
                heatmap = heatmap['heatmap']

                heatmap_nose = heatmap[:,:,0]
                heatmap_Leye = heatmap[:,:,4]
                heatmap_Reye = heatmap[:,:,5]
                [map_h,map_w] = heatmap_nose.shape

                if heatmap_nose.max()<0.1 or (heatmap_Leye.max()<0.1 and heatmap_Reye.max()<0.1):
                    self.cursor += 1
                    # for images without nose and one eye detected
                    featmap = np.zeros((1,self.dim_size,self.crop_size,self.crop_size))
                    featmaps.append(featmap)
                    one_label = np.zeros((1,4))
                    labels.append(one_label)
                    keep_mark = np.array([0],dtype='float32')
                    continue
                else:
                    i = i+1

                max_id_nose = np.unravel_index(np.argmax(heatmap_nose, axis=None), heatmap_nose.shape)
                max_id_Leye = np.unravel_index(np.argmax(heatmap_Leye, axis=None), heatmap_Leye.shape)
                max_id_Reye = np.unravel_index(np.argmax(heatmap_Reye, axis=None), heatmap_Reye.shape)

                if heatmap_Leye.max()<0.1 and heatmap_Reye.max()>=0.1:
                    base_d = np.abs(max_id_nose[0] - max_id_Reye[0])
                elif heatmap_Reye.max()<0.1 and heatmap_Leye.max()>=0.1:
                    base_d = np.abs(max_id_nose[0] - max_id_Leye[0])
                else:
                    base_d = max(np.abs(max_id_nose[0] - max_id_Reye[0]),
                                 np.abs(max_id_nose[0] - max_id_Leye[0]))

                # crop_x_min = int(max(max_id_nose[1]-2.5*base_d,0))
                # crop_x_max = int(min(max_id_nose[1]+2.5*base_d,map_w-1))
                # crop_y_min = int(max(max_id_nose[0]-3*base_d,0))
                # crop_y_max = int(min(max_id_nose[0]+2*base_d,map_h-1))

                # this is cropping based on the AFLW ground-truth
                gt_x0 = np.float32(max(one_rect_gt['x'],np.array([[0]],dtype='float32')))
                gt_y0 = np.float32(max(one_rect_gt['y'],np.array([[0]],dtype='float32')))
                gt_x1 = min(one_rect_gt['x'].astype('float32')+one_rect_gt['w'].astype('float32')
                    ,np.array([[map_w]],dtype='float32'))
                gt_y1 = min(one_rect_gt['y'].astype('float32')+one_rect_gt['h'].astype('float32')
                    ,np.array([[map_h]],dtype='float32'))
                crop_x_min = np.squeeze(gt_x0.astype('int16'))
                crop_x_max = np.squeeze(gt_x1.astype('int16'))
                crop_y_min = np.squeeze(gt_y0.astype('int16'))
                crop_y_max = np.squeeze(gt_y1.astype('int16'))

                one_crop_map_org = heatmap[crop_y_min:crop_y_max,crop_x_min:crop_x_max,:]
                one_crop_map_org = one_crop_map_org[:,:,[0,4,5,6,7]]
                one_crop_map = cv.resize(one_crop_map_org,(self.crop_size,self.crop_size))
                featmap = np.expand_dims(one_crop_map,0)
                featmap = np.transpose(featmap, [0, 3, 1, 2])

                keep_mark = np.array([1],dtype='float32')

                one_label = file[1]
                #----- normalize label -----------
                one_label[0] = (one_label[0]-R_MIN)/(R_MAX-R_MIN)
                one_label[1] = (one_label[1]-P_MIN)/(P_MAX-P_MIN)
                one_label[2] = (one_label[2]-Y_MIN)/(Y_MAX-Y_MIN)
                #---------------------------------
                one_label = np.concatenate((one_label,keep_mark),axis=0)
                one_label = np.expand_dims(one_label,0)

                featmaps.append(featmap)
                labels.append(one_label)

                self.cursor += 1
            else:
                self.reset_list()

        featmaps = np.concatenate(featmaps)
        labels = np.concatenate(labels)

        return (mx.nd.array(featmaps), mx.nd.array(labels))



    def reset_list(self):
        self.cursor = 0
        self.load_gtlist()
        if self.shuffle:
            np.random.shuffle(self.gtlist)



    @property
    def provide_data(self):
        """The name and shape of data provided by this iterator"""
        return [("data", (self.batch_size, self.dim_size, self.crop_size, self.crop_size))]

    @property
    def provide_label(self):
        """The name and shape of label provided by this iterator"""
        return [("l2_label", (self.batch_size, 3))]

    def reset(self):
        self.batch_count = 0

    def next(self):
        self.batch_count += 1
        if self.batch_count<=self.epoch_size:
            data = self.get_data()
            return DataBatch(data=[data[0]],label=[data[1]],pad=0)
        else:
            raise StopIteration
