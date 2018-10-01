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

#include "openheadpose/Utils.h"

int NB_ERRORS = 0;

void test_getColor()
{
  if(ohp::getColor(0) != cv::Scalar(0, 0, 255))
    NB_ERRORS++;

  if(ohp::getColor(1) != cv::Scalar(0, 255, 0))
    NB_ERRORS++;

  if(ohp::getColor(2) != cv::Scalar(0, 255, 255))
    NB_ERRORS++;

  if(ohp::getColor(3) != cv::Scalar(255, 0, 0))
    NB_ERRORS++;

  if(ohp::getColor(4) != cv::Scalar(255, 0, 255))
    NB_ERRORS++;

  if(ohp::getColor(6) != cv::Scalar(255, 255, 255))
    NB_ERRORS++;

  if(ohp::getColor(7) != cv::Scalar(0, 0, 0))
    NB_ERRORS++;

  if(ohp::getColor(8) != cv::Scalar(0, 0, 255))
    NB_ERRORS++;
}

int main()
{
  test_getColor();

  if(NB_ERRORS == 0)
    std::cout << "ok" << std::endl;

  return 0;
}
