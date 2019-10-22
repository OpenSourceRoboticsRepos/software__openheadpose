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

#ifndef _PoseEstimator_h_
#define _PoseEstimator_h_

#include <string>

#include <openpose/core/headers.hpp>
#include <openpose/filestream/headers.hpp>
#include <openpose/gui/headers.hpp>
#include <openpose/pose/headers.hpp>
#include <openpose/utilities/headers.hpp>

#include "openheadpose/Config.h"
#include "openheadpose/Pose.h"
#include "openheadpose/FaceRegressor.h"
#include "openheadpose/HeadPoseEstimator.h"

#include "opencv2/opencv.hpp"

namespace ohp {

/**
 * Run the head pose estimator on top of the openpose keypoints
 * estimator.
 */
class PoseEstimator
{
public:
  PoseEstimator(const Config& config);
  virtual ~PoseEstimator();

  /**
   * Estimate head pose
   */
  void estimate(const cv::Mat& image);

  inline const cv::Mat& getRenderOutput() const { return renderedImage; }

  inline std::vector<Pose> getPoses() const { return m_poses; }

  inline void setDrawOpenPose(bool b) { m_drawOpenPose = b; }
  inline void setDrawHeadPose(bool b) { m_drawHeadPose = b; }

protected:
  op::ScaleAndSizeExtractor scaleAndSizeExtractor;
  op::CvMatToOpInput cvMatToOpInput;
  op::CvMatToOpOutput cvMatToOpOutput;
  std::shared_ptr<op::PoseExtractorCaffe> poseExtractorPtr;
  std::shared_ptr<op::PoseGpuRenderer> poseGpuRenderer;

  op::PoseModel poseModel;
  bool isInitialized;
  op::Matrix outputImage;
  cv::Mat renderedImage; // Image for display

  bool m_drawOpenPose; // Whether to draw limbs on outputImage
  bool m_drawHeadPose; // Whether to draw head pose on outputImage

  FaceRegressor m_faceRegressor;
  HeadPoseEstimator m_headPoseEstimator;
  std::vector<Pose> m_poses;

};

} // namespace ohp

#endif /* _PoseEstimator_h_ */
