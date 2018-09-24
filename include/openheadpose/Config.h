/**
 * Copyright (c) 2018 Idiap Research Institute, http://www.idiap.ch/
 * Written by Olivier Canévet <olivier.canevet@idiap.ch>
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

#ifndef _OpenHeadPoseConfig_h_
#define _OpenHeadPoseConfig_h_

namespace ohp {

/**
 * Configuration helper to set OpenHeadPose instances
 */
class Config
{
public:
  // std::string faceRegressorPrefix;
  // std::string headPoseEstimatorPrefix;
  std::string openheadposeModelFolder;
  std::string openposeModelFolder;
  std::string outputSize;
  std::string netInputSize;
  std::string poseModel;
  double scale_gap;
  double scale_number;
  double render_threshold;
  double alpha_pose;
  double alpha_heatmap;
  bool disable_blending;
  int part_to_show;
  int num_gpu_start;
  bool drawOpenPose;
  bool drawHeadPose;

public:
  Config()
  {
    // faceRegressorPrefix = "models/face_regressor";
    // headPoseEstimatorPrefix = "models/head_pose_estimator";
    openheadposeModelFolder = "";
    openposeModelFolder = "";
    outputSize = "-1x-1";
    netInputSize = "-1x368";
    poseModel = "COCO";
    scale_gap = 0.3;
    scale_number = 1;
    render_threshold = 0.05;
    alpha_pose = 0.6;
    alpha_heatmap = 0.7;
    disable_blending = false;
    part_to_show = 0;
    num_gpu_start = 0;
    drawOpenPose = false;
    drawHeadPose = false;
  }

  virtual ~Config()
  {
  }

};

} // namespace ohp

#endif /* _OpenHeadPoseConfig_h_ */
