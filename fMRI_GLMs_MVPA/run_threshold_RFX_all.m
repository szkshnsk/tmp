function combined_manifest = run_threshold_RFX_all(extent_threshold_voxels)
% Threshold every completed RFX analysis with one common specification.
%
% Inference: p < 0.05, voxel-level FWE corrected.
% Default additional extent threshold: k = 10 voxels.

if nargin < 1 || isempty(extent_threshold_voxels)
    extent_threshold_voxels = 10;
end

script_dir = fileparts(mfilename('fullpath'));
addpath(script_dir)
group_model_dir = fullfile(script_dir, 'glm_000_mvpa');
analysis_names = { ...
    'rsa_000_SV', ...
    'rsa_001_CLIP', ...
    'rsa_001_CONV', ...
    'rsa_001_CLIP_partialCONV', ...
    'rsa_001_CONV_partialCLIP', ...
    'rsa_003_CLIP_LayerSV', ...
    'rsa_004_CLIP_AllLayers', ...
    'rsa_006_CLIP_CONV_GLM'};

combined_manifest = table();
for analysis_index = 1:numel(analysis_names)
    analysis_name = analysis_names{analysis_index};
    group_analysis_dir = fullfile(group_model_dir, analysis_name);
    analysis_manifest = run_threshold_RFX(group_analysis_dir, ...
        extent_threshold_voxels);
    analysis_column = repmat(string(analysis_name), ...
        height(analysis_manifest), 1);
    analysis_manifest = addvars(analysis_manifest, analysis_column, ...
        'Before', 1, 'NewVariableNames', 'analysis_name');
    combined_manifest = [combined_manifest; analysis_manifest]; %#ok<AGROW>
end

output_tag = sprintf('voxelFWE_p05_k%d', extent_threshold_voxels);
combined_manifest_file = fullfile(group_model_dir, ...
    [output_tag, '_all_RFX_manifest.csv']);
writetable(combined_manifest, combined_manifest_file);
fprintf('\nCreated %d thresholded RFX images.\n', ...
    height(combined_manifest))
fprintf('Combined manifest: %s\n', combined_manifest_file)

end
