function run00_def_ROI_ANAT()
%%
clear all; close all;

% 準備
marsbar('on')
roi_dir = 'roi_data/';

% Positive reward prediction error in the Reward trial.
roi_NAMES = {'VMPFC_CR','VS_R_CR','VS_L_CR'};
roi_XYZ = {
    [-2.0, 40.0, -6.0], [10.0, 12.0, -10.0], [-10.0, 8.0, -6.0]
};
roi_size = 8;

% Define and Save ROIs
for i = 1:length(roi_XYZ)
    for j = roi_size
        roi_tmp = maroi_sphere(struct('centre', roi_XYZ{i},'radius', j));
        saveroi(roi_tmp, [roi_dir,roi_NAMES{i}, '_', num2str(j), '_roi.mat']);
        save_as_image(roi_tmp, [roi_dir,roi_NAMES{i}, '_', num2str(j), '_roi.nii']);
    end
end

end

    