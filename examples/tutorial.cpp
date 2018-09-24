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

#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "openheadpose/Config.h"
#include "openheadpose/Utils.h"
#include "openheadpose/PoseEstimator.h"

/**
 * This a simple demo example of how to use the PoseEstimator class
 * and how to access its results (openpose keypoints and openheadpose
 * head pose) with PoseEstimator::getPoses().
 */
int main(int argc, char *argv[])
{
  if(argc != 4)
    {
      std::cout << "Usage:" << std::endl << std::endl;
      std::cout << "  ./tutorial <openpose_model_folder> "
                << "<openheadpose_model_folder> "
                << "<image_name>"
                << std::endl << std::endl;
      return 1;
    }

  ohp::Config config;
  config.openposeModelFolder = argv[1];
  config.openheadposeModelFolder = argv[2];
  config.poseModel = "BODY_25"; // or COCO
  config.drawOpenPose = false;
  config.drawHeadPose = true;

  const std::string image_name = argv[3];

  ohp::PoseEstimator pose_estimator(config);

  cv::Mat image = cv::imread(image_name);
  pose_estimator.estimate(image);

  std::vector<ohp::Pose> poses = pose_estimator.getPoses();

  for(size_t i=0 ; i<poses.size() ; ++i)
    std::cout << poses[i] << std::endl;

  cv::Mat render = pose_estimator.getRenderOutput();
  cv::imwrite("output.png", render);

  return 0;
}
