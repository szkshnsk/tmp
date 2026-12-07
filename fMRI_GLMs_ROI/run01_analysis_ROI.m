function run01_analysis_ROI
clear all; close all; clc;
marsbar('on')

% 基本情報
%subs_list = {'001','002','003','004','005','006','007','008','009','010','011','012','013','014','015','016','017','018','019','020','021','022','023','024','025','026','027','028','029','030','031'}; % 被験者リスト
subs_list = {'007','008','009','010','011','012','013','014','015','016','017','018','019','020','021','022','023','024','025','026','027','028','029','030','031'}; % 被験者リスト
%{
model_name_list = {'glm_000','glm_000_FD5'};
con_name_list = {
    {'ImagexValue','ImagexValue_1','ImagexValue_2','ImagexValue_3'}
    {'ImagexValue','ImagexValue_1','ImagexValue_2','ImagexValue_3'}
    };
%}
model_name_list = {'glm_000_FD2','glm_000_FD5'};
con_name_list = {
    {'ImagexValue'},{'ImagexValue'}
    };

% ROI情報
roi_dir = 'roi_data/';
roi_names = {'VMPFC_CR','VS_R_CR','VS_L_CR'};
roi_size = 8;

for i = 1:length(subs_list) % 被験者リスト

    for m = 1:length(model_name_list)

        model_name = model_name_list{m};
        con_name_list_tmp = con_name_list{m};

        % SPM.matの指定
        sub_dir = ['/Volumes/mri_suzuki7/FOOD_MRI/derivatives/sub-',subs_list{i},'/glm_model'];
        model_file = fullfile(sub_dir, model_name, 'SPM.mat'); disp(['GLM: ',model_file]);
        model_tmp = mardo(model_file);

        tic
        for r = 1:length(roi_names)
            for s = roi_size

                % ROI definition
                roi_file = [roi_dir,roi_names{r},'_',num2str(s),'_roi.mat']; disp(['ROI: ', roi_file])
                roi_tmp = maroi(roi_file);

                % モデルの推定
                Y = get_marsy(roi_tmp, model_tmp, 'mean');
                result_tmp = estimate(model_tmp, Y);

                % コントラストの推定
                for c = 1:length(con_name_list_tmp)
                    con_name = con_name_list_tmp{c}; disp(con_name); % コントラスト名の指定
                    t_con = get_contrast_by_name(model_tmp,con_name); % コントラストの指定
                    [result_tmp Ic] = add_contrasts(result_tmp, t_con);
                    stat_struct = compute_contrasts(result_tmp, Ic);
                    disp(stat_struct.con)
                    beta = stat_struct.con;

                    % 結果の保存
                    fname_save = ['roi_results/sub',subs_list{i},'_',model_name,'_',con_name,'_',roi_names{r},'_',num2str(s)];
                    save(fname_save,'beta');

                end

            end

        end
        toc

    end

end

end