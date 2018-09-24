% OpenHeadPose estimates the head pose of a person from the heat maps
% of the OpenPose output.
%
% Copyright (c) 2018 Idiap Research Institute, http://www.idiap.ch/
% Written by Yuanzhouhan Cao <yuanzhouhan.cao@idiap.ch>
%
% Redistribution and use in source and binary forms, with or without
% modification, are permitted provided that the following conditions
% are met:
%
% 1. Redistributions of source code must retain the above copyright
% notice, this list of conditions and the following disclaimer.
%
% 2. Redistributions in binary form must reproduce the above copyright
% notice, this list of conditions and the following disclaimer in the
% documentation and/or other materials provided with the distribution.
%
% 3. Neither the name of the copyright holder nor the names of its
% contributors may be used to endorse or promote products derived from
% this software without specific prior written permission.
%
% THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
% "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
% LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
% FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
% COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
% INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
% BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
% LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
% CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
% LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
% ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
% POSSIBILITY OF SUCH DAMAGE.

function resize_single_faces(path_to_aflw_data_flickr)
%
% INPUTS
%
% path_to_aflw_data_flickr : path to folder AFLW/aflw/data/flickr/
%                            of the AFLW data set
%
% This function is for preprocessing the AFLW images that with only
% one annotated face. Specifically, this will resize the entire image
% to a reasonable size.
% Each line of "single_faces.txt" should be organized as:
% (face_id,image_path,y,x,w,h)

fid = fopen('single_faces.txt','r');
save_folder = 'aflw_contex_faces_single/';
if ~exist(save_folder)
    mkdir(save_folder);
end
tline = fgetl(fid);
img_id = 0;
while ischar(tline)
    if mod(img_id+1,500)==0
        fprintf('%d\n',img_id);
    end
    tline_split = strsplit(tline,',');
    I = imread(fullfile(path_to_aflw_data_flickr, tline_split{2}));

    if length(size(I))<3
        I = cat(3,I,I,I);
    end

    % rescale to a reasonable size
    [h_new2,w_new2,~] = size(I);
    if max(h_new2,w_new2)<256
        resize_ratio = 256/max(h_new2,w_new2);
        I_resz = imresize(I,resize_ratio);
    elseif min(h_new2,w_new2)>960
        resize_ratio = 960/min(h_new2,w_new2);
        I_resz = imresize(I,resize_ratio);
    else
        resize_ratio = 1;
        I_resz = I;
    end

    imwrite(I_resz,sprintf('%s%06d%s',save_folder,str2num(tline_split{1}),'.jpg'));

    tline = fgetl(fid);
    img_id = img_id+1;


end
fclose(fid);

end
