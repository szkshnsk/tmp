function run_model_1st_mvpa
%%
clear all; close all; clc;
%subs_list = {'001','002','003','004','005','006','007','008','009','010','011','012','013','014','015','016','017','018','019','020','021','022','023','024','025','026','027','028','029','030','031'}; % 被験者リスト
%subs_list = {'004','005','006','007','008','009','010','011','012','013','014','015','016','017','018','019','020','021','022','023','024','025','026','027','028','029','030','031'}; % 被験者リスト
subs_list = {'021','022','023','024','025','026','027','028','029','030','031'}; % 被験者リスト
sess = {'01','02','03'};
runs_tmp = {'1','2','3','4'};
model_name_list = {'glm_000b_mvpa','glm_000c_mvpa'};
spm_get_defaults('stats.maxmem', 8 * 1024^3); % メモリの拡張（8GB）

% Censoring パラメータ
fd_thr = 0.9;   % mm しきい値（例：0.5）
head_radius = 50;    % FD 計算用の頭半径 [mm]

% Subjects list
for i = 1:length(subs_list)

    spm('Defaults', 'fMRI'); % Initialise SPM
    spm_jobman('initcfg'); % Initialise cfg_util

    for n = 1:length(model_name_list)

        %spm fmri
        model_name = model_name_list{n};

        %%%%% ディレクトリの設定
        dir_data_sub = ['/Volumes/mri_suzuki7/FOOD_MRI/derivatives/sub-',subs_list{i},'/spm_data'];
        dir_data_model = ['/Volumes/mri_suzuki7/FOOD_MRI/derivatives/sub-',subs_list{i},'/glm_model/',model_name];

        %%%%%%%%%% Model Specification %%%%%%%%%%
        matlabbatch{1}.spm.stats.fmri_spec.dir = {dir_data_model};
        matlabbatch{1}.spm.stats.fmri_spec.timing.units = 'secs';
        matlabbatch{1}.spm.stats.fmri_spec.timing.RT = 0.8;
        matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t = 60;
        matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t0 = 30;
        cnt = 0;
        for s = 1:length(sess)

            %%%%% 一部の欠損データを処理 %%%%%
            if isequal(subs_list{i},'016') && isequal(sess{s},'03'), runs = {'1','2'}; else runs = runs_tmp; end

            for j = 1:length(runs)
                data_fMRI = cellstr(spm_select('FPList',dir_data_sub,['^sub-',subs_list{i},'_ses-',sess{s},'_task-food_run-0',runs{j},'_space-MNI152NLin2009cAsym_desc-preproc_bold.nii'])); disp(data_fMRI)
                if isempty(data_fMRI), fprintf('*** WARNING: no fMRI files for sub-%s ses-%s run-%s, skipping this run.\n',subs_list{i}, sess{s}, runs{j}); end
                cnt = cnt + 1;
                matlabbatch{1}.spm.stats.fmri_spec.sess(cnt).scans = data_fMRI;
                matlabbatch{1}.spm.stats.fmri_spec.sess(cnt).cond = struct('name', {}, 'onset', {}, 'duration', {}, 'tmod', {}, 'pmod', {});
                model_name_tmp = [model_name,'_',num2str(cnt)];
                model_name_tmp = fullfile(dir_data_model, strcat(model_name_tmp, '.mat')); disp(model_name_tmp)
                matlabbatch{1}.spm.stats.fmri_spec.sess(cnt).multi = cellstr(model_name_tmp);
                matlabbatch{1}.spm.stats.fmri_spec.sess(cnt).regress = struct('name', {}, 'val', {});

                % Addition of the motion correction parameters
                confounds = tdfread([dir_data_sub,'/sub-',subs_list{i},'_ses-',sess{s},'_task-food_run-0',runs{j},'_desc-confounds_timeseries.tsv']);
                data_MC = [confounds.trans_x, confounds.trans_y, confounds.trans_z, confounds.rot_x, confounds.rot_y, confounds.rot_z];
                writematrix(data_MC, [dir_data_sub,'/rp_sub-',subs_list{i},'_ses-',sess{s},'_task-food_run-0',runs{j},'_desc-confounds_timeseries.txt'], 'Delimiter', 'tab');
                file_MC = [dir_data_sub,'/rp_sub-',subs_list{i},'_ses-',sess{s},'_task-food_run-0',runs{j},'_desc-confounds_timeseries.txt'];
                rp = load(file_MC);
                [X, prop_censored] = get_FD_from_rp(rp, fd_thr, head_radius); disp(prop_censored)
                reg_file = fullfile(dir_data_sub, sprintf('multi_reg_food_run0%s.txt',num2str(cnt)));
                writematrix(X, reg_file, 'Delimiter','\t');
                %writematrix(rp, reg_file, 'Delimiter','\t');
                matlabbatch{1}.spm.stats.fmri_spec.sess(cnt).multi_reg = {reg_file};

                matlabbatch{1}.spm.stats.fmri_spec.sess(cnt).hpf = 128; %%%%%
            end
        end

        matlabbatch{1}.spm.stats.fmri_spec.fact = struct('name', {}, 'levels', {});
        matlabbatch{1}.spm.stats.fmri_spec.bases.hrf.derivs = [0 0];
        matlabbatch{1}.spm.stats.fmri_spec.volt = 1;
        matlabbatch{1}.spm.stats.fmri_spec.global = 'None';
        matlabbatch{1}.spm.stats.fmri_spec.mthresh = 0; %%%%%%%%%%
        fname_mask = fullfile(dir_data_sub,['sub-', subs_list{i}, '_space-MNI152NLin2009cAsym_desc-brain_mask.nii']);
        disp(['Mask file: ', fname_mask])
        %matlabbatch{1}.spm.stats.fmri_spec.mask = {fname_mask};
        matlabbatch{1}.spm.stats.fmri_spec.mask = {''};
        matlabbatch{1}.spm.stats.fmri_spec.cvi = 'AR(1)';

        %%%%%%%%%% Model Estimation %%%%%%%%%%
        disp('Estimated model:');
        disp(cellstr(fullfile(dir_data_model,'SPM.mat')))
        matlabbatch{2}.spm.stats.fmri_est.spmmat = cellstr(fullfile(dir_data_model,'SPM.mat'));
        matlabbatch{2}.spm.stats.fmri_est.write_residuals = 0;
        matlabbatch{2}.spm.stats.fmri_est.method.Classical = 1;

        spm_jobman('run', matlabbatch); % exerting the processing!
        clear matlabbatch

    end

end
