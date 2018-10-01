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

#include <iostream>
#include <sstream>

#include "openheadpose/Pose.h"

int NB_ERRORS = 0;

void test_initialization()
{
  ohp::Pose p;

  if(p.yaw() != 0)
    {
      NB_ERRORS++;
      std::cout << "yaw should be 0 after initialization" << std::endl;
    }
  if(p.pitch() != 0)
    {
      NB_ERRORS++;
      std::cout << "pitch should be 0 after initialization" << std::endl;
    }
  if(p.roll() != 0)
    {
      NB_ERRORS++;
      std::cout << "roll should be 0 after initialization" << std::endl;
    }
}


void test_assignment_rpy()
{
  double yaw = 1.1234;
  double pitch = -123.456;
  double roll = +0.007;

  ohp::Pose p;
  p.yaw() = yaw;
  p.pitch() = pitch;
  p.roll() = roll;

  if(p.yaw() != yaw)
    {
      NB_ERRORS++;
      std::cout << "Unexpected value for yaw" << std::endl;
    }
  if(p.pitch() != pitch)
    {
      NB_ERRORS++;
      std::cout << "Unexpected value for pitch" << std::endl;
    }
  if(p.roll() != roll)
    {
      NB_ERRORS++;
      std::cout << "Unexpected value for roll" << std::endl;
    }
}


void test_assignment_keypoints()
{
  const op::PoseModel model = op::PoseModel::COCO_18;
  const int nb_parts = static_cast<int>(op::getPoseNumberBodyParts(model));

  std::vector<float> keypoints;
  for(int i=0 ; i<3*nb_parts ; ++i)
    keypoints.push_back(static_cast<float>(i));

  {
    ohp::Pose pose(keypoints, model);
    std::vector<float> kpts = pose.keypoints();
    if(kpts != keypoints)
      {
        NB_ERRORS++;
        std::cout << "Keypoints are not equal" << std::endl;
      }
  }

  {
    ohp::Pose pose(&keypoints[0], model);
    std::vector<float> kpts = pose.keypoints();
    if(kpts != keypoints)
      {
        NB_ERRORS++;
        std::cout << "Keypoints are not equal" << std::endl;
      }
  }
}


int main()
{
  test_initialization();
  test_assignment_rpy();
  test_assignment_keypoints();

  if(NB_ERRORS == 0)
    std::cout << "ok" << std::endl;

  return 0;
}
