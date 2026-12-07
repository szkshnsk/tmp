function threshold_manifest = run_threshold_RFX_004_CLIP_AllLayers( ...
    group_analysis_dir, extent_threshold_voxels)
% Compatibility wrapper for thresholding the CLIP AllLayers RFX models.
%
% New code should call run_threshold_RFX or run_threshold_RFX_all.

script_dir = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(group_analysis_dir)
    group_analysis_dir = fullfile(script_dir, 'glm_000_mvpa', ...
        'rsa_004_CLIP_AllLayers');
end
if nargin < 2 || isempty(extent_threshold_voxels)
    extent_threshold_voxels = 10;
end

threshold_manifest = run_threshold_RFX(group_analysis_dir, ...
    extent_threshold_voxels);

end
