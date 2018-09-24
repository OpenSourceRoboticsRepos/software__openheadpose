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

#ifndef _Pose_h_
#define _Pose_h_

#include <iostream>
#include <vector>

#include <openpose/pose/headers.hpp>

namespace ohp {

class Pose
{
public:
  Pose(const std::vector<float>& keypoints=std::vector<float>(),
       op::PoseModel poseModel=op::PoseModel::COCO_18,
       int x=0, int y=0, int w=0, int h=0,
       double yaw=0.0, double pitch=0.0, double roll=0.0);

  Pose(const float *keypoints,
       op::PoseModel poseModel=op::PoseModel::COCO_18,
       int x=0, int y=0, int w=0, int h=0,
       double yaw=0.0, double pitch=0.0, double roll=0.0);

  virtual ~Pose();

  const std::vector<float>& keypoints() const { return m_keypoints; };
  std::vector<float>& keypoints() { return m_keypoints; };

  const op::PoseModel& poseModel() const { return m_poseModel; }
  op::PoseModel& poseModel() { return m_poseModel; }

  const int& headX() const { return m_headX; }
  int& headX() { return m_headX; }

  const int& headY() const { return m_headY; }
  int& headY() { return m_headY; }

  const int& headWidth() const { return m_headWidth; }
  int& headWidth() { return m_headWidth; }

  const int& headHeight() const { return m_headHeight; }
  int& headHeight() { return m_headHeight; }

  const double& yaw() const { return m_yaw; }
  double& yaw() { return m_yaw; }

  const double& pitch() const { return m_pitch; }
  double& pitch() { return m_pitch; }

  const double& roll() const { return m_roll; }
  double& roll() { return m_roll; }

protected:
  /**
   * OpenPose pose model type to properly parse m_keypoints.
   *
   * This variable is needed to access the index of a body joint in
   * m_keypoints with function poseBodyPartMapStringToKey. For instance:
   *
   * ~~~~~
   * Pose pose;
   * // Fill pose values
   * op::PoseModel model = pose.poseModel();
   * std::vector<float> kpts = pose.keypoints();
   * int nose_idx = poseBodyPartMapStringToKey(model, "Nose");
   * float x_nose = kpts[nose_idx];
   * float y_nose = kpts[nose_idx + 1];
   * float c_nose = kpts[nose_idx + 2];
   * ~~~~~
   */
  op::PoseModel m_poseModel;

  /**
   * Concatenated keypoints (x, y, c) as returned by
   * poseExtractorPtr->getPoseKeypoints()
   */
  std::vector<float> m_keypoints;

  /**
   * Starting x for head bounding box
   */
  int m_headX;

  /**
   * Starting y for head bounding box
   */
  int m_headY;

  /**
   * Head width (x axis)
   */
  int m_headWidth;

  /**
   * Head height (y axis)
   */
  int m_headHeight;

  /**
   * Head yaw
   */
  double m_yaw;

  /**
   * Head pitch
   */
  double m_pitch;

  /**
   * Head roll
   */
  double m_roll;

};

std::ostream& operator<<(std::ostream& os, const Pose& p);

} // namespace ohp

#endif /* _Pose_h_ */
