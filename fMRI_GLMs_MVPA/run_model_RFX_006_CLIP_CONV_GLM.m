function run_model_RFX_006_CLIP_CONV_GLM
% Group RFX for the joint CLIP + ConvNeXt GLM-based RSA.
%
% Run after run_mvpa_rsa006_CLIP_CONV_GLM. One one-sample RFX model is
% estimated for each subject-level effect:
%   1: CLIP_unique
%   2: CONV_unique
%   3: CLIP_minus_CONV
%
% For effect 3, the positive contrast is CLIP > ConvNeXt and the negative
% contrast is ConvNeXt > CLIP. All maps are thresholded at voxel-level FWE
% p < 0.05 with an additional extent threshold of k = 10 voxels.

close all
clc

%% Settings

subjects = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
model_name = 'glm_000_mvpa';
analysis_name = 'rsa_006_CLIP_CONV_GLM';
effect_names = {'CLIP_unique', 'CONV_unique', 'CLIP_minus_CONV'};
smooth_fwhm_mm = [4 4 4];
extent_threshold_voxels = 10;
overwrite_existing = false;

script_dir = fileparts(mfilename('fullpath'));
derivatives_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';
group_model_dir = fullfile(script_dir, model_name);
group_mask_file = fullfile(group_model_dir, 'group_mask.nii');
group_analysis_dir = fullfile(group_model_dir, analysis_name);

assert(exist('spm', 'file') == 2, 'SPM is not on the MATLAB path.')
assert(exist('spm_jobman', 'file') == 2, ...
    'SPM job manager is not on the MATLAB path.')
assert(exist('spm_smooth', 'file') == 2, ...
    'SPM smoothing function is not on the MATLAB path.')
assert(isfolder(derivatives_dir), ...
    'Derivatives directory not found: %s', derivatives_dir)
assert(isfile(group_mask_file), ...
    'Group mask not found: %s', group_mask_file)
if ~isfolder(group_analysis_dir), mkdir(group_analysis_dir); end

spm('Defaults', 'fMRI');
spm_jobman('initcfg');
group_mask_header = spm_vol(group_mask_file);
num_effects = numel(effect_names);
group_output_dirs = strings(num_effects, 1);

%% One group model per effect

for effect_index = 1:num_effects
    effect_name = effect_names{effect_index};
    fprintf('\n========== Effect %d/%d: %s ==========\n', ...
        effect_index, num_effects, effect_name)
    output_dir = fullfile(group_analysis_dir, num2str(effect_index));
    prepare_output_directory(output_dir, overwrite_existing)
    group_output_dirs(effect_index) = string(output_dir);

    source_files = strings(numel(subjects), 1);
    smoothed_files = strings(numel(subjects), 1);
    scans = cell(numel(subjects), 1);

    for subject_index = 1:numel(subjects)
        subject = subjects{subject_index};
        subject_analysis_dir = fullfile(derivatives_dir, ...
            ['sub-', subject], 'glm_model', model_name, analysis_name);
        manifest_file = fullfile(subject_analysis_dir, ...
            'effect_manifest.csv');
        assert(isfile(manifest_file), ...
            'Effect manifest not found for sub-%s: %s', ...
            subject, manifest_file)
        manifest = readtable(manifest_file, 'TextType', 'string', ...
            'Delimiter', ',', 'VariableNamingRule', 'preserve');
        required_variables = {'effect_index','effect_name','output_file'};
        assert(height(manifest) == num_effects && ...
            all(ismember(required_variables, ...
            manifest.Properties.VariableNames)), ...
            'Invalid effect manifest: %s', manifest_file)
        row = manifest(manifest.effect_index == effect_index, :);
        assert(height(row) == 1 && ...
            row.effect_name == string(effect_name), ...
            'Effect %d does not match %s.', effect_index, manifest_file)

        source_file = char(row.output_file);
        expected_source_file = fullfile(subject_analysis_dir, ...
            sprintf('searchlight_effect_%d.nii', effect_index));
        assert(string(source_file) == string(expected_source_file), ...
            'Unexpected output path in %s.', manifest_file)
        assert(isfile(source_file), ...
            'Searchlight effect map not found: %s', source_file)
        smoothed_file = fullfile(subject_analysis_dir, ...
            sprintf('s_searchlight_effect_%d.nii', effect_index));

        if ~isfile(smoothed_file)
            fprintf('Smoothing sub-%s, effect %d\n', ...
                subject, effect_index)
            spm_smooth(source_file, smoothed_file, smooth_fwhm_mm);
        end
        assert(isfile(smoothed_file), ...
            'Smoothed map was not created: %s', smoothed_file)
        assert_same_geometry(group_mask_header, ...
            spm_vol(smoothed_file), smoothed_file)

        source_files(subject_index) = string(source_file);
        smoothed_files(subject_index) = string(smoothed_file);
        scans{subject_index} = [smoothed_file, ',1'];
    end

    %% Specify, estimate, and contrast the one-sample model

    clear matlabbatch
    matlabbatch{1}.spm.stats.factorial_design.dir = {output_dir};
    matlabbatch{1}.spm.stats.factorial_design.des.t1.scans = scans;
    matlabbatch{1}.spm.stats.factorial_design.cov = ...
        struct('c', {}, 'cname', {}, 'iCFI', {}, 'iCC', {});
    matlabbatch{1}.spm.stats.factorial_design.multi_cov = ...
        struct('files', {}, 'iCFI', {}, 'iCC', {});
    matlabbatch{1}.spm.stats.factorial_design.masking.tm.tm_none = 1;
    matlabbatch{1}.spm.stats.factorial_design.masking.im = 1;
    matlabbatch{1}.spm.stats.factorial_design.masking.em = ...
        {[group_mask_file, ',1']};
    matlabbatch{1}.spm.stats.factorial_design.globalc.g_omit = 1;
    matlabbatch{1}.spm.stats.factorial_design.globalm.gmsca.gmsca_no = 1;
    matlabbatch{1}.spm.stats.factorial_design.globalm.glonorm = 1;

    spm_mat_file = fullfile(output_dir, 'SPM.mat');
    matlabbatch{2}.spm.stats.fmri_est.spmmat = {spm_mat_file};
    matlabbatch{2}.spm.stats.fmri_est.write_residuals = 0;
    matlabbatch{2}.spm.stats.fmri_est.method.Classical = 1;

    matlabbatch{3}.spm.stats.con.spmmat = {spm_mat_file};
    if effect_index == 3
        positive_name = 'CLIP > CONV';
        negative_name = 'CONV > CLIP';
    else
        positive_name = [effect_name, ' > 0'];
        negative_name = [effect_name, ' < 0'];
    end
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.name = positive_name;
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.weights = 1;
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.sessrep = 'none';
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.name = negative_name;
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.weights = -1;
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.sessrep = 'none';
    matlabbatch{3}.spm.stats.con.delete = 1;

    fprintf('Running RFX with %d subjects. Output: %s\n', ...
        numel(subjects), output_dir)
    spm_jobman('run', matlabbatch);

    save(fullfile(output_dir, 'RFX_settings.mat'), ...
        'subjects', 'model_name', 'analysis_name', 'effect_index', ...
        'effect_name', 'source_files', 'smoothed_files', 'scans', ...
        'smooth_fwhm_mm', 'group_mask_file', ...
        'extent_threshold_voxels');
end

%% Save mapping and threshold every contrast

effect_index = (1:num_effects)';
effect_name = string(effect_names(:));
group_output_dir = group_output_dirs;
rfx_manifest = table(effect_index, effect_name, group_output_dir);
writetable(rfx_manifest, fullfile(group_analysis_dir, ...
    'RFX_effect_manifest.csv'));
run_threshold_RFX(group_analysis_dir, extent_threshold_voxels);

fprintf('\nCompleted %d RFX models in:\n%s\n', ...
    num_effects, group_analysis_dir)

end

function prepare_output_directory(output_dir, overwrite_existing)

if isfolder(output_dir)
    contents = dir(output_dir);
    contents = contents(~ismember({contents.name}, {'.','..'}));
    if ~isempty(contents)
        assert(overwrite_existing, [ ...
            'RFX output directory is not empty: %s\n', ...
            'Review it before setting overwrite_existing=true.'], ...
            output_dir)
        rmdir(output_dir, 's');
        mkdir(output_dir);
    end
else
    mkdir(output_dir);
end

end

function assert_same_geometry(reference_header, other_header, other_file)

same_dimensions = isequal(reference_header.dim, other_header.dim);
same_affine = max(abs(reference_header.mat(:) - ...
    other_header.mat(:))) < 1e-4;
assert(same_dimensions && same_affine, ...
    'Image geometry does not match the group mask: %s', other_file)

end
