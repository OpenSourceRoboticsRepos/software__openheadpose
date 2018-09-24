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

function rectify_contex_mult_faces(path_to_aflw_data_flickr)
%
% INPUTS
%
% path_to_aflw_data_flickr : path to folder AFLW/aflw/data/flickr/
%                            of the AFLW data set
%
% This function is for preprocessing the AFLW images that contain multiple
% faces. Specifically, it will first crop each face with the maximum possible
% context, then resize the faces to a reasonable size.
% Each line of "single_faces.txt" should be organized as:
% (face_id,image_path,y,x,w,h)

fid = fopen('mult_faces.txt','r');
save_folder = 'aflw_contex_faces_mult/';
if ~exist(save_folder)
    mkdir(save_folder);
end
tline = fgetl(fid);
img_id = 0;
temp_cnt = 0;
while ischar(tline)

    if mod(img_id+1,500)==0
        fprintf('%d\n',img_id);
    end

    tline_split = strsplit(tline,',');

    all_x = [str2num(tline_split{4})]; all_y = [str2num(tline_split{3})];
    all_w = [str2num(tline_split{6})]; all_h = [str2num(tline_split{5})];
    all_face_id = [str2num(tline_split{1})];
    img = imread(fullfile(path_to_aflw_data_flickr, tline_split{2}));
    if length(size(img))<3
        img = cat(3,img,img,img);
    end

    tline_next = fgetl(fid);
    tline_next_split = strsplit(tline_next,',');

    while strcmp(tline_split{2},tline_next_split{2})

        all_x = [all_x,str2num(tline_next_split{4})];
        all_y = [all_y,str2num(tline_next_split{3})];
        all_w = [all_w,str2num(tline_next_split{6})];
        all_h = [all_h,str2num(tline_next_split{5})];
        all_face_id = [all_face_id,str2num(tline_next_split{1})];

        tline_next = fgetl(fid);
        tline_next_split = strsplit(tline_next,',');
    end


    all_boxes = cat(1,all_x,all_y,all_w,all_h)';
    all_intersect = rectint(all_boxes,all_boxes);
    if isdiag(all_intersect)
        temp_cnt=temp_cnt+1;

        all_x_end = all_x + all_w;
        all_y_end = all_y + all_h;
        for face_id = 1:length(all_face_id)

            tmp_id = all_x(face_id)-all_x_end;
            x_min = max(all_x_end(tmp_id>0));
            if isempty(x_min); x_min=0; end;

            tmp_id = all_y(face_id)-all_y_end;
            y_min = max(all_y_end(tmp_id>0));
            if isempty(y_min); y_min=0; end;

            tmp_id = all_x_end(face_id)-all_x;
            x_end = min(all_x(tmp_id<0));
            if isempty(x_end); x_end=all_x_end(face_id); end;

            tmp_id = all_y_end(face_id)-all_y;
            y_end = min(all_y(tmp_id<0));
            if isempty(y_end); y_end=all_y_end(face_id); end;

            face_crop = imcrop(img,[x_min,y_min,x_end-x_min,y_end-y_min]);

            %--- x_min and y_min in rectified face ------
            new_x_min = all_x(face_id)-x_min; new_y_min = all_y(face_id)-y_min;
            %--------------

            % rescale to a reasonable size
            [h_new2,w_new2,~] = size(face_crop);
            if max(h_new2,w_new2)<256
                resize_ratio = 256/max(h_new2,w_new2);
                face_crop = imresize(face_crop,resize_ratio);
            elseif min(h_new2,w_new2)>960
                resize_ratio = 960/min(h_new2,w_new2);
                face_crop = imresize(face_crop,resize_ratio);
            else
                resize_ratio=1;
            end

            % this is to save the cropped face images
            imwrite(face_crop,sprintf('%s%06d%s',save_folder,all_face_id(face_id),'.jpg'));

        end

    else

        for face_id = 1:length(all_face_id)

            face_crop = imcrop(img,[all_x(face_id),all_y(face_id),all_w(face_id),all_h(face_id)]);
            % rescale to a reasonable size
            [h_new2,w_new2,~] = size(face_crop);
            if max(h_new2,w_new2)<256
                resize_ratio = 256/max(h_new2,w_new2);
                face_crop = imresize(face_crop,resize_ratio);
            elseif min(h_new2,w_new2)>960
                resize_ratio = 960/min(h_new2,w_new2);
                face_crop = imresize(face_crop,resize_ratio);
            else
                resize_ratio=1;
            end

            % this is to save the cropped face images
            imwrite(face_crop,sprintf('%s%06d%s',save_folder,all_face_id(face_id),'.jpg'));

        end

    end


    tline = tline_next;
    img_id = img_id+1;


end
fclose(fid);

end