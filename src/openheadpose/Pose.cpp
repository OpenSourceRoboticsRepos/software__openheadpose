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

#include "openheadpose/Pose.h"

namespace ohp {

Pose::
Pose(const std::vector<float>& keypoints,
     op::PoseModel poseModel,
     int x, int y, int w, int h,
     double yaw, double pitch, double roll):
  m_keypoints(keypoints),
  m_poseModel(poseModel),
  m_headX(x), m_headY(y), m_headWidth(w), m_headHeight(h),
  m_yaw(yaw), m_pitch(pitch), m_roll(roll)
{
}

Pose::
Pose(const float *keypoints,
     op::PoseModel poseModel,
     int x, int y, int w, int h,
     double yaw, double pitch, double roll):
  m_poseModel(poseModel),
  m_headX(x), m_headY(y), m_headWidth(w), m_headHeight(h),
  m_yaw(yaw), m_pitch(pitch), m_roll(roll)
{
  const int nb_parts = static_cast<int>(op::getPoseNumberBodyParts(poseModel));
  m_keypoints = std::vector<float>(keypoints, keypoints + 3*nb_parts);
}

Pose::
~Pose()
{
}

std::ostream& operator<<(std::ostream& os, const Pose& p)
{
  os << "yaw " << p.yaw() << " pitch " << p.pitch() << " roll " << p.roll();
  return os;
}

} // namespace ohp
