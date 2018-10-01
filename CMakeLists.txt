# OpenHeadPose estimates the head pose of a person from the heat maps
# of the OpenPose output.
#
# Copyright (c) 2018 Idiap Research Institute, http://www.idiap.ch/
# Written by Olivier Canévet <olivier.canevet@idiap.ch>
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

CMAKE_MINIMUM_REQUIRED(VERSION 3.0)

PROJECT(openheadpose)

SET(CMAKE_CXX_FLAGS
  "-ansi -Wall -Wextra -pedantic -Wdouble-promotion -Wunsafe-loop-optimizations -Wconversion -Wshadow"
  )

ADD_DEFINITIONS(-std=c++11)
SET(BUILD_SHARED_LIBS TRUE)
SET(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

ENABLE_TESTING()

LIST(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Modules")

SET(OPENHEADPOSE_DEP_LIBS "" CACHE INTERNAL "")

FIND_PACKAGE(OpenCV 3 REQUIRED)
INCLUDE_DIRECTORIES(${OpenCV_INCLUDE_DIRS})
LIST(APPEND OPENHEADPOSE_DEP_LIBS ${OpenCV_LIBS})

FIND_PACKAGE(GFlags REQUIRED)
LIST(APPEND OPENHEADPOSE_DEP_LIBS ${GFLAGS_LIBRARY})

FIND_PACKAGE(Glog REQUIRED)
LIST(APPEND OPENHEADPOSE_DEP_LIBS ${GLOG_LIBRARY})

FIND_PACKAGE(Boost COMPONENTS filesystem REQUIRED)
LIST(APPEND OPENHEADPOSE_DEP_LIBS ${Boost_LIBRARIES})

FIND_PACKAGE(CUDA REQUIRED)
INCLUDE_DIRECTORIES(${CUDA_INCLUDE_DIRS})

FIND_PACKAGE(OpenPose REQUIRED)
INCLUDE_DIRECTORIES(${OpenPose_INCLUDE_DIRS})
LIST(APPEND OPENHEADPOSE_DEP_LIBS ${OpenPose_LIBS})

FIND_LIBRARY(Caffe_LIBS NAMES caffe HINTS ${OpenPose_PATH}/lib)
LIST(APPEND OPENHEADPOSE_DEP_LIBS ${Caffe_LIBS})

INCLUDE_DIRECTORIES(include)

SET(DIRS src examples tests)
FOREACH(d ${DIRS})
  MESSAGE(STATUS "Adding directory ${d}")
  ADD_SUBDIRECTORY(${d})
ENDFOREACH()

IF(UNIX OR APPLE)
  INSTALL(DIRECTORY ${CMAKE_SOURCE_DIR}/include/openheadpose DESTINATION include)
ENDIF(UNIX OR APPLE)
