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

#include "openheadpose/PoseEstimator.h"
#include "openheadpose/Utils.h"

#include <iostream>

namespace ohp {

PoseEstimator::
PoseEstimator(const Config& config):
  scaleAndSizeExtractor(op::flagsToPoint(op::String(config.netInputSize), "-1x368"),
                        0.0f,
                        op::flagsToPoint(op::String(config.outputSize), "-1x-1"),
                        config.scale_number,
                        config.scale_gap),
  cvMatToOpInput{op::flagsToPoseModel(op::String(config.poseModel))},
  isInitialized(false),
  m_drawOpenPose(config.drawOpenPose),
  m_drawHeadPose(config.drawHeadPose)
{
  op::Point<int> netInputSize =
    op::flagsToPoint(op::String(config.netInputSize), "-1x368");

  poseModel = op::flagsToPoseModel(op::String(config.poseModel));

  if(poseModel!=op::PoseModel::COCO_18 && poseModel!=op::PoseModel::BODY_25)
    throw std::runtime_error("Only COCO_18 (COCO) and BODY_25 is handled");


  std::string faceRegressorPrefix = config.openheadposeModelFolder + "face_regressor_";
  std::string headPoseEstimatorPrefix = config.openheadposeModelFolder + "head_pose_estimator_";

  if(poseModel==op::PoseModel::COCO_18)
    {
     faceRegressorPrefix += "coco";
     headPoseEstimatorPrefix += "coco";
    }
  else if(poseModel==op::PoseModel::BODY_25)
    {
     faceRegressorPrefix += "body25";
     headPoseEstimatorPrefix += "body25";
    }

  m_faceRegressor = FaceRegressor(faceRegressorPrefix),
  m_headPoseEstimator = HeadPoseEstimator(headPoseEstimatorPrefix),

  poseExtractorPtr =
    std::make_shared<op::PoseExtractorCaffe>(poseModel,
                                             config.openposeModelFolder,
                                             config.num_gpu_start);

  poseGpuRenderer = std::make_shared<op::PoseGpuRenderer>
    (poseModel,
     poseExtractorPtr,
     static_cast<float>(config.render_threshold),
     !config.disable_blending,
     static_cast<float>(config.alpha_pose),
     static_cast<float>(config.alpha_heatmap));

  poseGpuRenderer->setElementToRender(config.part_to_show);

}

PoseEstimator::
~PoseEstimator()
{
}

void
PoseEstimator::
estimate(const cv::Mat& image)
{
  if(!isInitialized)
    {
      poseExtractorPtr->initializationOnThread();
      poseGpuRenderer->initializationOnThread();
      isInitialized = true;
    }

  m_poses.clear();

  const op::Point<int> imageSize{image.cols, image.rows};

  op::OpOutputToCvMat opOutputToCvMat;

  std::vector<double> scaleInputToNetInputs;
  std::vector<op::Point<int>> netInputSizes;

  double scaleInputToOutput;
  op::Point<int> outputResolution;
  std::tie(scaleInputToNetInputs,
           netInputSizes,
           scaleInputToOutput,
           outputResolution) = scaleAndSizeExtractor.extract(imageSize);

  const op::Matrix imageToProcess = OP_CV2OPCONSTMAT(image);

  const auto netInputArray = cvMatToOpInput.createArray(imageToProcess,
                                                        scaleInputToNetInputs,
                                                        netInputSizes);

  auto outputArray = cvMatToOpOutput.createArray(imageToProcess,
                                                 scaleInputToOutput,
                                                 outputResolution);

  poseExtractorPtr->forwardPass(netInputArray,
                                imageSize,
                                scaleInputToNetInputs);

  const op::Array<float> poseKeypoints = poseExtractorPtr->getPoseKeypoints();
  const auto scaleNetToOutput = poseExtractorPtr->getScaleNetToOutput();

  if(m_drawOpenPose)
    poseGpuRenderer->renderPose(outputArray,
                                poseKeypoints,
                                scaleInputToOutput,
                                scaleNetToOutput);

  outputImage = opOutputToCvMat.formatToCvMat(outputArray);

  renderedImage = OP_OP2CVCONSTMAT(outputImage);

  // Head pose estimation
  const float* map_ptr = poseExtractorPtr->getHeatMapCpuConstPtr();
  const auto map_size = poseExtractorPtr->getHeatMapSize();  // size:1x57xhxw
  // assume batch size is 1
  std::vector<float> map_vec {map_ptr,
                              map_ptr+map_size[1]*map_size[2]*map_size[3]};

  int kpts_num = 8;
  int input_h = 128;
  int input_w = 128;   // dimension of network input


  int nose_idx = poseBodyPartMapStringToKey(poseModel, "Nose");
  int neck_idx = poseBodyPartMapStringToKey(poseModel, "Neck");
  int rshl_idx = poseBodyPartMapStringToKey(poseModel, "RShoulder");
  int lshl_idx = poseBodyPartMapStringToKey(poseModel, "LShoulder");
  int reye_idx = poseBodyPartMapStringToKey(poseModel, "REye");
  int leye_idx = poseBodyPartMapStringToKey(poseModel, "LEye");
  int rear_idx = poseBodyPartMapStringToKey(poseModel, "REar");
  int lear_idx = poseBodyPartMapStringToKey(poseModel, "LEar");

  // int kpidx[] = {0,1,2,5,14,15,16,17};
  int kpidx[] = { nose_idx, neck_idx, rshl_idx, lshl_idx,
                  reye_idx, leye_idx, rear_idx, lear_idx };

  // variable to save seperate heat maps, in the form of matrice vector
  cv::Mat map_cvarr[kpts_num];

  // variable to save concatenated heat maps
  cv::Mat map_cvarr_concat;

  for(int i=0;i<kpts_num;i++)
    {
      std::vector<float> map_vec_sep {
        map_ptr + kpidx[i]*map_size[2]*map_size[3],
        map_ptr + (kpidx[i]+1)*map_size[2]*map_size[3]};

      cv::Mat map_cvarr_sep;
      map_cvarr_sep = cv::Mat(map_vec_sep, true);
      map_cvarr_sep = map_cvarr_sep.reshape(1, map_size[2]);
      map_cvarr[i] = map_cvarr_sep;
    }

  cv::merge(map_cvarr, kpts_num, map_cvarr_concat);
  cv::Mat map_cvarr_org_size;

  cv::resize(map_cvarr_concat,
             map_cvarr_org_size,
             cv::Size(image.cols, image.rows),
             0,0); // resize to original size

  // obtain the positions of nose and eyes
  // std::string kpts_s = poseKeypoints.toString();
  // std::cout << kpts_s << std::endl;

  int volume = static_cast<int>(poseKeypoints.getVolume());

  const int nb_parts = static_cast<int>(op::getPoseNumberBodyParts(poseModel));
  const int nb_maps = 3*nb_parts;

  if(volume>=nb_maps)
    {
      if((volume % nb_maps) != 0)
        std::cout << "Problem not modulo " << nb_maps << std::endl;

      int nb_persons = volume/nb_maps;

      for(int p=0 ; p<nb_persons ; ++p)
        {
          // {x,y,score}
          float nose[] = { poseKeypoints.at(p*nb_maps + 3*nose_idx),
                           poseKeypoints.at(p*nb_maps + 3*nose_idx + 1),
                           poseKeypoints.at(p*nb_maps + 3*nose_idx + 2) };

          float leye[] = { poseKeypoints.at(p*nb_maps + 3*leye_idx),
                           poseKeypoints.at(p*nb_maps + 3*leye_idx + 1),
                           poseKeypoints.at(p*nb_maps + 3*leye_idx + 2) };
          float reye[] = { poseKeypoints.at(p*nb_maps + 3*reye_idx),
                           poseKeypoints.at(p*nb_maps + 3*reye_idx + 1),
                           poseKeypoints.at(p*nb_maps + 3*reye_idx + 2) };

          // Nose not visible
          if(nose[2] < 0.1) continue;

          // Neither of the eyes visible
          if(leye[2] < 0.1 && reye[2] < 0.1) continue;

          // std::cout << "nose " << nose[0] << " "
          //           << nose[1] << " "
          //           << nose[2] << " "
          //           << std::endl;

          // std::cout << "leye " << leye[0] << " "
          //           << leye[1] << " "
          //           << leye[2] << " "
          //           << std::endl;

          // std::cout << "reye " << reye[0] << " "
          //           << reye[1] << " "
          //           << reye[2] << " "
          //           << std::endl;

          // BodyPose bp(poseModel, poseKeypoints.getConstPtr() + p*nb_maps);
          // std::cout << bp << std::endl;

          // std::vector<float> keypoints;
          // for(int i=0 ; i<3*nb_parts ; ++i)
          //     keypoints.push_back(poseKeypoints.at(p*nb_maps + i));

          // calculate the base distance (nose to one eye)
          float base_d = 3.0f;
          float base_ratio = 3.0f;

          if(leye[2]<0.1 && reye[2]>=0.1)
            {
              base_d = std::abs(round(reye[1]) - round(nose[1]));
            }
          else if(reye[2]<0.1 && leye[2]>=0.1)
            {
              base_d = std::abs(round(leye[1]) - round(nose[1]));
            }
          else
            {
              base_d = std::max(abs(round(leye[1]) - round(nose[1])),
                                abs(round(reye[1]) - round(nose[1])));
            }

          // std::cout << "base_d " << base_d << std::endl;
          // std::cout << "base_ratio*base_d " << base_ratio*base_d << std::endl;

          // obtain cropping coordinates
          int crop_x_min = round(nose[0]) - base_ratio*base_d;
          crop_x_min = std::max(0, crop_x_min);
          int crop_y_min = round(nose[1]) - base_ratio*base_d;
          crop_y_min = std::max(0, crop_y_min);
          int crop_x_max = round(nose[0]) + base_ratio*base_d;
          crop_x_max = std::min(image.cols, crop_x_max);
          int crop_y_max = round(nose[1]) + base_ratio*base_d;
          crop_y_max = std::min(image.rows, crop_y_max);

          // std::cout << "map_cvarr_org_size.rows " << map_cvarr_org_size.rows << std::endl;
          // std::cout << "map_cvarr_org_size.cols " << map_cvarr_org_size.cols << std::endl;
          // std::cout << "crop_y_min " << crop_y_min
          //           << " crop_y_max " << crop_y_max
          //           << " crop_x_min " << crop_x_min
          //           << " crop_x_max " << crop_x_max << std::endl;

          if(crop_x_min >= crop_x_max || crop_y_min >= crop_y_max)
            {
              continue;
            }

          cv::Mat map_cvarr_cropped_net1 =
            map_cvarr_org_size(cv::Range(crop_y_min, crop_y_max),
                               cv::Range(crop_x_min, crop_x_max));  // cropping (y,x)
          if(((crop_x_max - crop_x_min) > 10) &&
             ((crop_y_max - crop_y_min) > 10))
            {
              // this is the input to the face regressor network
              cv::Mat map_cvarr_resz_net1;

              cv::resize(map_cvarr_cropped_net1,
                         map_cvarr_resz_net1,
                         cv::Size(input_w,input_h),
                         0,0);

              // prediction
              std::vector<cv::Mat> input_channels_facereg;
              const float* output_ptr_facereg =
                m_faceRegressor.Predict(&input_channels_facereg,
                                 map_cvarr_resz_net1,
                                 input_h,
                                 input_w);

              std::vector<float> output_coords {output_ptr_facereg,
                                                output_ptr_facereg+4};

              // normalize the output coords back with ref to original
              // cropping (before resize)
              float norm_info_facebox[] = {(float)map_cvarr_cropped_net1.cols,
                                           (float)map_cvarr_cropped_net1.rows,
                                           (float)nose[0],
                                           (float)nose[1]};

              int x0 = std::max((int)(norm_info_facebox[2] -
                                      output_coords[0]*norm_info_facebox[0]),
                                0);
              int y0 = std::max((int)(norm_info_facebox[3] -
                                      output_coords[1]*norm_info_facebox[1]),
                                0);

              int x1 = std::min((int)(norm_info_facebox[2] +
                                      output_coords[2]*norm_info_facebox[0]),
                                map_cvarr_org_size.size().width);
              int y1 = std::min((int)(norm_info_facebox[3] +
                                      output_coords[3]*norm_info_facebox[1]),
                                map_cvarr_org_size.size().height);


              // To avoid any issue with cropping, check again
              if(x0>=x1 || x0>=map_cvarr_org_size.size().width ||
                 y0>=y1 || y0>=map_cvarr_org_size.size().height)
                {
                  std::cout << "[PoseEstimator] Need to skip this box:"
                            << " x0 " << x0 << " x1 " << x1
                            << " y0 " << y0 << " y1 " << y1 << std::endl;
                  continue;
                }

              // cropping (y,x)
              cv::Mat map_cvarr_cropped_net2 =
                map_cvarr_org_size(cv::Range(y0, y1),cv::Range(x0, x1));

              std::vector<cv::Mat> map_cvarr_cropped_net2_split;
              cv::split(map_cvarr_cropped_net2,map_cvarr_cropped_net2_split);

              std::vector<cv::Mat> map_cvarr_tmp;
              int kpidx2[] = { 0, 4, 5, 6, 7 };
              for(int i=0 ; i<5 ; i++)
                {
                  map_cvarr_tmp.push_back
                    (map_cvarr_cropped_net2_split.at(kpidx2[i]));
                }

              cv::Mat map_cvarr_net2;
              cv::merge(map_cvarr_tmp, map_cvarr_net2);

              // this is the input to the hpe network
              cv::Mat map_cvarr_resz_net2;
              cv::resize(map_cvarr_net2,
                         map_cvarr_resz_net2,
                         cv::Size(input_w, input_h),
                         0,0);

              // prediction
              std::vector<cv::Mat> input_channels;
              const float* output_ptr =
                m_headPoseEstimator.Predict(&input_channels,
                                            map_cvarr_resz_net2,
                                            input_h,
                                            input_w);

              std::vector<float> output_pose { output_ptr, output_ptr+3 };

              // r_max, r_min, p_max, p_min, y_max, y_min
              float norm_info[] = { 3.12439,-3.11063,
                                    1.57080,-1.57080,
                                    2.93117,-2.18298 };
              output_pose[0] = (output_pose[0]*(norm_info[0]-norm_info[1]) +
                                norm_info[1]);
              output_pose[1] = (output_pose[1]*(norm_info[2]-norm_info[3]) +
                                norm_info[3]);
              output_pose[2] = (output_pose[2]*(norm_info[4]-norm_info[5]) +
                                norm_info[5]);

              // std::vector<double> pose(output_pose.begin(), output_pose.end());
              // std::vector<double> bounding_box;
              // bounding_box.push_back(crop_x_min);
              // bounding_box.push_back(crop_y_min);
              // bounding_box.push_back(crop_x_max - crop_x_min);
              // bounding_box.push_back(crop_y_max - crop_y_min);

              m_poses.push_back(Pose(poseKeypoints.getConstPtr() + p*nb_maps,
                                     poseModel,
                                     crop_x_min, crop_y_min,
                                     crop_x_max - crop_x_min,
                                     crop_y_max - crop_y_min,
                                     output_pose[2],
                                     output_pose[1],
                                     output_pose[0]));


            }
        }

      if(m_drawHeadPose)
        for(size_t i=0 ; i<m_poses.size() ; ++i)
          ohp::draw_head_pose(renderedImage, m_poses[i]);

    }
}

} // namespace ohp
