/**
 * Copyright (c) 2018 Idiap Research Institute, http://www.idiap.ch/
 * Written by Olivier Canévet <olivier.canevet@idiap.ch>
 * and Yuanzhouhan Cao <yuanzhouhan.cao@idiap.ch>
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above
 * copyright notice, this list of conditions and the following
 * disclaimer in the documentation and/or other materials provided
 * with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived
 * from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 * FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 * COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
 * INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
 * STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
 * OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "openheadpose/FaceRegressor.h"
#include <opencv2/core/core.hpp>

namespace ohp {

FaceRegressor::
FaceRegressor()
{
}

FaceRegressor::
FaceRegressor(const std::string& prefix)
{
  const std::string model_file = prefix + ".prototxt";
  const std::string trained_file = prefix + ".caffemodel";
  caffe::Caffe::set_mode(caffe::Caffe::GPU);
  net_face_reg.reset(new caffe::Net<float>(model_file, caffe::TEST));
  net_face_reg->CopyTrainedLayersFrom(trained_file);
}

FaceRegressor::
~FaceRegressor()
{
}

const float*
FaceRegressor::
Predict(std::vector<cv::Mat>* input_channels,
        const cv::Mat& heatmap,
        int input_h,
        int input_w)
{
  caffe::Blob<float>* input_layer = net_face_reg->input_blobs()[0];
  input_layer->Reshape(1,input_layer->channels(),input_h,input_w);
  net_face_reg->Reshape();


  float* input_data = input_layer->mutable_cpu_data();
  for (int i = 0; i < input_layer->channels(); ++i)
    {
      cv::Mat channel(input_h, input_w, CV_32FC1, input_data);
      input_channels->push_back(channel);
      input_data += input_w * input_h;
    }
  cv::split(heatmap, *input_channels);

  CHECK(reinterpret_cast<float*>(input_channels->at(0).data)
    == net_face_reg->input_blobs()[0]->cpu_data())
  << "Input channels are not wrapping the input layer of the network.";

  net_face_reg->Forward();

  caffe::Blob<float>* output_layer = net_face_reg->output_blobs()[0];

  return output_layer->cpu_data();
}

} // namespace ohp
